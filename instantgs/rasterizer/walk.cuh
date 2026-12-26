#pragma once
#include <cuda_fp16.h>
#include "rasterizer/surfel_sample.cuh"

#include "rasterizer/projection.cuh"
namespace disc {
__device__ inline int packed(const Workspace &w, int id) {
    int h = w.k.height, x = id % w.k.width, row = id / w.k.width;
    return ((row / h) * 3 * pixel2Rows(h) + (row % h) / 2) * 2 * w.k.width + x * 2 + (row % h) % 2;
}
constexpr int span = (1 << shift);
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
static_assert(BLOCK_SIZE == 64 && span == 32 && sizeof(Prefix) == 8 * sizeof(float));
// Five FP32 planes per reserved bucket. Normal training uses eight planes
// per occupied bucket in the very same arena. In unusually dense frames
// reconstruct uncached states from sorted tile hits; never truncate a tile.
template<bool N> __device__ inline void storePrefix(const Workspace &w, int b, int p, Prefix v) {
    if constexpr(N) if (b >= w.buckets*5/8) return;
    float *t = w.prefix + size_t(b) * prefixStride * (N?8:5);
    t[p] = v.t;
    if constexpr(N) reinterpret_cast<float3*>(t+5*prefixStride)[p]=v.normal;
    reinterpret_cast<float4 *>(t + prefixStride)[p] = vec(v.rgb, v.z);
}
template<bool N> __device__ __forceinline__ Prefix loadPrefix(const Workspace &w, int b, int p,
        int x, int y, int view, int start, int end) {
    if constexpr(N) if(b >= w.buckets*5/8) {
        Prefix state{1.f};
        Ray r=ray(w.k,x,y);
        for(int j=start;j<end;++j) {
            Plane f=w.frame[view*w.count+surfel(w,j)];
            float a=sample(f,r).alpha;
            if (!a) continue;
            float weight=state.t*a;
            float3 nn={f.cx.z,f.cy.z,f.c0.z};
            state.normal=add(state.normal,mul(nn,-copysignf(weight*rsqrtf(inner(nn,nn)),f.c0.w)));
            state.rgb=add(state.rgb,mul(xyz3(f.rgba),weight));
            state.z+=weight*sample(f,r).z;
            state.t*=1.f-a;
        }
        return state;
    }
    const float *t = w.prefix + size_t(b) * prefixStride * (N?8:5);
    float4 v = reinterpret_cast<const float4 *>(t + prefixStride)[p];
    return {t[p], xyz3(v), v.w,N?reinterpret_cast<const float3*>(t+5*prefixStride)[p]:float3{}};
}
template <bool training,bool N=false> __device__ inline void walk(Workspace w, TileGrid grid) {
    int tile = blockIdx.x, id;
    int2 range = w.range[tile];
    unsigned first = 0;
    if constexpr (training) {
        __shared__ unsigned start;
        int nb = (range.y - range.x + span - 1) >> shift;
        if (!threadIdx.x) {
            start = nb ? atomicAdd(w.nb, nb) : 0;
            w.bucket_end[tile] = start;
            if constexpr(N) if (nb && start+nb>w.buckets*5/8)
                atomicAdd(w.tile_stats+2,1ull);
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
                storePrefix<N>(w, b, threadIdx.x, p);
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
                if (!training || w.auxiliary || N) {
                    if (A < .5f && A + weight >= .5f)
                        med = s.z;
                    float3 nn = {f.cx.z, f.cy.z, f.c0.z};
                    n = add(n, mul(nn, -copysignf(weight * rsqrtf(inner(nn, nn)), f.c0.w)));
                }
                p.normal=n;
                A += weight;
                p.rgb = add(p.rgb, mul(xyz3(f.rgba), weight));
                p.z += weight * s.z;
                p.t *= 1.f - s.alpha;
            }
            if constexpr (training)
                if (threadIdx.x < 32)
                    storePrefix<N>(w, b, BLOCK_SIZE + threadIdx.x, diagonal);
        }
    }
    if constexpr(training) {
        if(w.gate) {
            // 1 is the mandatory dense refresh. Only count tiles with at least one pair.
            if(w.gate==1 || range.x==range.y){
                if(!threadIdx.x){
                    w.tile_active[tile]=1;
                    if(range.x!=range.y) atomicAdd(w.tile_stats+1,1ull);
                }
            } else {
                int b=tile>=w.nt, j=id-b*w.np;
                float e=0, z=0, nv=0, nz=0;
                if(valid) {
                    const auto gt=w.views[b].color+j;
                    e=fabsf(p.rgb.x-gt[0]*(1.f/255))+fabsf(p.rgb.y-gt[w.np]*(1.f/255))+fabsf(p.rgb.z-gt[2*w.np]*(1.f/255));
                    nv=1;
                    float obs=w.views[b].z[j];
                    if(obs>.1f && obs<8.f && A>=.5f){z=fabsf(p.z/A-obs);nz=1;}
                }
                __shared__ float4 sums[2];
                for(int i=16;i;i>>=1) {
                    e+=__shfl_down_sync(~0u,e,i); z+=__shfl_down_sync(~0u,z,i);
                    nv+=__shfl_down_sync(~0u,nv,i); nz+=__shfl_down_sync(~0u,nz,i);
                }
                if(!(threadIdx.x&31)) sums[threadIdx.x>>5]={e,z,nv,nz};
                __syncthreads();
                if(!threadIdx.x){
                    float4 a=sums[0],b=sums[1];
                    bool on=a.x+b.x>=3*w.threshold*(a.z+b.z) || 3*(a.y+b.y)>w.threshold*(a.w+b.w);
                    w.tile_active[tile]=on;
                    atomicAdd(w.tile_stats+1,1ull);
                    if(!on)atomicAdd(w.tile_stats,1ull);
                }
            }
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
