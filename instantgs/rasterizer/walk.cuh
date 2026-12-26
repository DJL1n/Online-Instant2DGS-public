#pragma once
#include <cuda_fp16.h>
#include "rasterizer/surfel_sample.cuh"
#include "rasterizer/kernels.h"
#include "rasterizer/projection.cuh"
namespace disc {
__device__ inline int packed(const Workspace &w, int id) {
    int h = w.k.height, x = id % w.k.width, row = id / w.k.width;
    return ((row / h) * 3 * pixel2Rows(h) + (row % h) / 2) * 2 * w.k.width + x * 2 + (row % h) % 2;
}
constexpr int span = FORWARD::bucketSpan<int>(shift);
__device__ inline bool pixel(Workspace w, TileGrid grid, int tile, Ray &r, int &id) {
    auto a = tileCamera<false>(tile >= w.nt ? tile - w.nt : tile, grid);
    int x = a.tile_x * BLOCK_X + threadIdx.x % BLOCK_X;
    int y = a.tile_y * BLOCK_Y + threadIdx.x / BLOCK_X;
    r = ray(w.k, x, y);
    id = (int(tile >= w.nt)) * w.np + y * w.k.width + x;
    return x < w.k.width && y < w.k.height;
}
__device__ inline int surfel(Workspace w, int pos) { return int(w.order[pos] & 0x1fffffull); }
// Lane l begins at pixel 31-l. Each bucket carries its regular prefix
// and the 32 diagonal initial states. Store as coalesced planes of FP32.
constexpr int prefixStride = BLOCK_SIZE + span;
static_assert(BLOCK_SIZE == 64 && span == 32 && sizeof(Prefix) == 5 * sizeof(float));
__device__ inline void storePrefix(const Workspace &w, int b, int p, Prefix v) {
    auto t = reinterpret_cast<float *>(w.prefix + size_t(b) * prefixStride);
    t[p] = v.t;
    reinterpret_cast<float4 *>(t + prefixStride)[p] = vec(v.rgb, v.z);
}
__device__ inline Prefix loadPrefix(const Workspace &w, int b, int p) {
    auto t = reinterpret_cast<const float *>(w.prefix + size_t(b) * prefixStride);
    float4 v = reinterpret_cast<const float4 *>(t + prefixStride)[p];
    return {t[p], xyz3(v), v.w};
}
template <bool training> __device__ inline void walk(Workspace w, TileGrid grid) {
    int tile = blockIdx.x, id;
    int2 range = w.range[tile];
    unsigned first = 0;
    if constexpr (training) {
        __shared__ unsigned start;
        int nb = (range.y - range.x + span - 1) >> shift;
        if (!threadIdx.x) {
            start = nb ? atomicAdd(w.nb, nb) : 0;
            w.bucket_end[tile] = start;
        }
        __syncthreads();
        first = start;
        for (int i = threadIdx.x; i < nb; i += BLOCK_SIZE)
            w.owner[first + i] = tile;
    }
    Ray r;
    bool valid = pixel(w, grid, tile, r, id);
    Prefix p = {1.f, {0, 0, 0}, 0};
    float3 n = {0, 0, 0};
    float med = 0, A = 0;
    int base = (int(tile >= w.nt)) * w.count;
    __shared__ Plane cache[64];
    for (int start = range.x; start < range.y; start += 64) {
        int size = min(range.y - start, 64);
        // An entire 64-pixel tile has less than one float ulp of
        // residual transmittance. Do not read a prefix for skipped work.
        if (start > range.x && __syncthreads_and(!valid || p.t <= 0x1p-24f)) {
            if constexpr (training)
                for (int j = ((start - range.x) >> shift) + threadIdx.x;
                     j < ((range.y - range.x + span - 1) >> shift); j += BLOCK_SIZE)
                    w.owner[first + j] = -1;
            break;
        }
        if (threadIdx.x < size)
            cache[threadIdx.x] = w.frame[base + surfel(w, start + threadIdx.x)];
        __syncthreads();
        if (!valid)
            continue;
        for (int offset = 0; offset < size; offset += span) {
            int b = first + ((start - range.x + offset) >> shift);
            if constexpr (training)
                storePrefix(w, b, threadIdx.x, p);
            Prefix diagonal{};
#pragma unroll 4
            for (int l = 0; l < min(span, size - offset); ++l) {
                if constexpr (training) {
                    if (l == 31 - threadIdx.x)
                        diagonal = p;
                }
                int a = offset + l;
                const Plane f = cache[a];
                auto s = sample(f, r);
                if (!s.alpha)
                    continue;
                float weight = p.t * s.alpha;
                if (!training || w.auxiliary) {
                    if (A < .5f && A + weight >= .5f)
                        med = s.z;
                    float3 nn = {f.cx.z, f.cy.z, f.c0.z};
                    n = add(n, mul(nn, -copysignf(weight * rsqrtf(inner(nn, nn)), f.c0.w)));
                }
                A += weight;
                p.rgb = add(p.rgb, mul(xyz3(f.rgba), weight));
                p.z += weight * s.z;
                p.t *= 1.f - s.alpha;
            }
            if constexpr (training)
                if (threadIdx.x < 32)
                    storePrefix(w, b, BLOCK_SIZE + threadIdx.x, diagonal);
        }
    }
    if (!valid)
        return;
    float *o = w.image + id * outputs;
    o[0] = p.rgb.x;
    o[1] = p.rgb.y;
    o[2] = p.rgb.z;
    if constexpr (training) {
        int a = packed(w, id);
        int d = 2 * pixel2Rows(w.k.height) * w.k.width;
        for (int c = 0; c < 3; c++)
            reinterpret_cast<__half *>(w.pixels)[a + c * d] = __float2half(o[c]);
    }
    o[3] = A;
    o[4] = A > 0 ? p.z / A : 0;
    o[5] = med;
    o[6] = n.x;
    o[7] = n.y;
    o[8] = n.z;
}
inline int tiles(Camera k) { return horizontalTiles(k.width) * verticalTiles(k.height); }
} // namespace disc
