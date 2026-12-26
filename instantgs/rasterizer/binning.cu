#include "rasterizer/walk.cuh"
#include "common/radix_sort.h"
namespace disc {
__global__ void resetCUDA(const __grid_constant__ Workspace w, radix_sort::ClearPlan c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.head_words)
        c.base[i] = 0;
    if(i<12) w.dpose[i]=0.f;
    if (i < w.batch * w.nt)
        w.range[i] = {0, 0};
    if (!i)
        *w.nb = *w.pair_count = 0;
}
// The homography maps the 3-sigma disk to a convex ellipse if its
// support remains in front of the camera. Relative to projected p the
// inside test is a quadratic with a positive-definite leading matrix.
struct Footprint {
    float a, b, c, l, m, radius2;
    bool valid;
    __device__ Footprint(const Frame &f, const Plane &t, Camera k) {
        radius2 = f.radius2;
        float iz = f.p.z / f.area;
        float ix = iz / k.fx, iy = iz / k.fy;
        float3 X = mul(xyz3(t.cx), ix), Y = mul(xyz3(t.cy), iy);
        a = X.x * X.x + X.y * X.y - radius2 * X.z * X.z;
        b = X.x * Y.x + X.y * Y.y - radius2 * X.z * Y.z;
        c = Y.x * Y.x + Y.y * Y.y - radius2 * Y.z * Y.z;
        // k_w(center)=det(M)/p.z. Normalize by scale product, retaining tilt.
        float z = t.c0.w / f.area;
        l = radius2 * z * X.z;
        m = radius2 * z * Y.z;
        valid = f.p.z * f.p.z > radius2 * (f.u.z * f.u.z + f.v.z * f.v.z) && a > 0 && c > 0;
        constant = radius2 * z * z;
    }
    float constant;
    __device__ float value(float x, float y) const {
        return x * (a * x + 2 * b * y - 2 * l) + y * (c * y - 2 * m) - constant;
    }
    __device__ bool intersects(float x, float y) const {
        float ex = x + BLOCK_X - 1, ey = y + BLOCK_Y - 1;
        float u = fmaxf(x, fminf(0.f, ex)), v = fmaxf(y, fminf(0.f, ey));
        if (u * u + v * v <= radius2 * sigma2 + .01f)
            return true;
        // Any path from projected p to this rectangle enters via a facing edge.
        float tx = fminf(ex, fmaxf(x, (l - b * v) * invFast(a)));
        float ty = fminf(ey, fmaxf(y, (m - b * u) * invFast(c)));
        return (u != 0 && value(u, ty) <= .01f) || (v != 0 && value(tx, v) <= .01f);
    }
};

// Reserve output per warp. Whole tiles from both cameras share one sorted stream.
// A single very large projected rectangle would serialize the entire warp.
// Test a warp of tiles per iteration. Bound |ku| and |kv| from below and
// |kw| from above, including rectangles intersecting the camera plane.
__device__ void largeBox(const Workspace &w, int b, unsigned large, int4 rect, uint64_t mykey,
                         Plane plane) {
    const int lane = threadIdx.x & 31;
    while (large) {
        int id = __ffs(large) - 1;
        large &= large - 1;
        auto share = [&](auto a) { return __shfl_sync(~0u, a, id); };
        int x0 = share(rect.x), y0 = share(rect.y);
        int width = share(rect.z) - x0, count = width * (share(rect.w) - y0);
        uint64_t key = share(mykey);
        auto broadcast = [&](float4 v) {
            return make_float4(share(v.x), share(v.y), share(v.z), share(v.w));
        };
        float4 o = broadcast(plane.c0), a = broadcast(plane.cx), c = broadcast(plane.cy);
        constexpr float hx = (BLOCK_X - 1) * .5f, hy = (BLOCK_Y - 1) * .5f;
        float ix = __frcp_rn(w.k.fx), iy = __frcp_rn(w.k.fy);
        auto radius = [&](float k, float dx, float dy) {
            return (hx + .005f) * ix * fabsf(dx) + (hy + .005f) * iy * fabsf(dy) +
                   2.e-6f * fabsf(k);
        };
        float ex = radius(o.x, a.x, c.x), ey = radius(o.y, a.y, c.y), ez = radius(o.z, a.z, c.z);
        for (int offset = 0; offset < count; offset += 32) {
            int t = offset + lane, v = t / width;
            int x = x0 + t - v * width, y = y0 + v;
            float sx = x * BLOCK_X + hx, sy = y * BLOCK_Y + hy;
            float rx = (sx - w.k.cx) * ix, ry = (sy - w.k.cy) * iy;
            float dx = fmaxf(0.f, fabsf(sx - a.w) - hx), dy = fmaxf(0.f, fabsf(sy - c.w) - hy);
            float u = fmaxf(0.f, fabsf(o.x + rx * a.x + ry * c.x) - ex);
            float vmin = fmaxf(0.f, fabsf(o.y + rx * a.y + ry * c.y) - ey);
            float z = fabsf(o.z + rx * a.z + ry * c.z) + ez;
            bool hit = w.square || dx * dx + dy * dy <= support2 * sigma2 + .01f ||
                       u * u + vmin * vmin <= support2 * z * z;
            unsigned bits = __ballot_sync(~0u, t < count && hit);
            if (!bits)
                continue;
            int start = lane == 0 ? atomicAdd(w.pair_count, __popc(bits)) : 0;
            int dst = __shfl_sync(~0u, start, 0) + __popc(bits & ((1u << lane) - 1));
            if ((bits & (1u << lane)) && dst < w.pairs)
                w.keys[dst] = (uint64_t(b * w.nt + y * horizontalTiles(w.k.width) + x) << 48) | key;
        }
    }
}

__global__ void projectCUDA(const __grid_constant__ Workspace w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    int k = i + b * w.count;
    Frame f{};
    Plane t{};
    if (i < (w.external_map ? w.count : *w.active)) {
        f = makeFrame(w.x, i, w.k, w.views[b].pose, w.square);
        if (f.rect.z) {
            w.frame[k] = t = factor(f);
            w.grad[k] = {};
            if(w.lambda_n>0) w.normal_grad[k]={};
        }
        w.live[k] = 0;
    }
    int4 a = f.rect;
    int n = (a.z - a.x) * (a.w - a.y);
    unsigned mask = ~0u;
    if (n > 1 && n <= 32 && !w.square) {
        Footprint fp(f, t, w.k);
        if (fp.valid) {
            mask = 0;
            int bit = 0;
            for (int y = a.y; y < a.w; y++)
                for (int x = a.x; x < a.z; x++) {
                    bool keep = fp.intersects(x * BLOCK_X - f.center.x, y * BLOCK_Y - f.center.y);
                    mask |= (unsigned)keep << bit++;
                }
            n = __popc(mask);
        }
    }
    // Layout is 16 bits of tile, 24 bits of rebased Z, and 21 bits of surfel ID.
    // Rebase positive Z at 1/16 m. This removes a radix pass without changing
    // depth comparisons within the sensor domain or the five discarded mantissa bits.
    uint64_t key =
        (uint64_t(min(0xffffffu, (__float_as_uint(f.p.z) - 0x3d800000u) >> 5)) << 24) | i;
    unsigned large = __ballot_sync(~0u, n > 128);
    if (large)
        largeBox(w, b, large, a, key, t);
    if (n > 128)
        n = 0;
    int end = n;
    for (int d = 1; d < 32; d *= 2) {
        int u = __shfl_up_sync(~0u, end, d);
        if ((threadIdx.x & 31) >= d)
            end += u;
    }
    int base = 0;
    if ((threadIdx.x & 31) == 31 && end)
        base = atomicAdd(w.pair_count, end);
    int j = __shfl_sync(~0u, base, 31) + end - n;
    if (!n || j + n > w.pairs)
        return;
    for (int y = a.y; y < a.w; y++)
        for (int x = a.x; x < a.z; x++) {
            if (mask & 1u)
                w.keys[j++] = (uint64_t(b * w.nt + y * horizontalTiles(w.k.width) + x) << 48) | key;
            mask = (n > 32 ? ~0u : mask >> 1);
        }
}
__global__ void countCUDA(const __grid_constant__ Workspace w, bool train) {
    unsigned n = *w.pair_count;
    if (n > w.pairs) {
        w.stats[0] = 1;
        *w.pair_count = 0;
        return;
    }
    if (train) {
        w.stats[1] += n;
        w.stats[2] += w.batch;
        w.stats[3]++;
    }
}
__global__ void rangesCUDA(const __grid_constant__ Workspace w, bool resolve) {
    int n = *w.pair_count;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += blockDim.x * gridDim.x) {
        int t = w.order[j] >> 48;
        if (resolve) w.keys[j]=w.order[j]>>24;
        if (!j || t != (w.order[j - 1] >> 48))
            w.range[t].x = j;
        if (j == n - 1 || t != (w.order[j + 1] >> 48))
            w.range[t].y = j + 1;
    }
}
} // namespace disc

namespace disc {
// Stable secondary surfel ID for external VJPs. Immutable run labels in dead sort input.
// A unique writer per equal-depth run; no writes to adjacent runs.
__global__ void resolveTiesCUDA(const __grid_constant__ Workspace w) {
    const int n=*w.pair_count;
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j+1<n;j+=gridDim.x*blockDim.x){
        auto key=w.keys[j];
        if(key!=w.keys[j+1] || (j && w.keys[j-1]==key)) continue;
        for(int k=j+1;k<n && w.keys[k]==key;k++){
            auto x=w.order[k];int i=k;
            while(i>j && w.order[i-1]>x){w.order[i]=w.order[i-1];--i;}
            w.order[i]=x;
        }
    }
}
}
