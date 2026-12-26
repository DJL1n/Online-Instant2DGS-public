#include "rasterizer/walk.cuh"
namespace disc {
__device__ inline void accumulate(float3 *dst, float3 v) {
    atomicAdd(&dst->x, v.x);
    atomicAdd(&dst->y, v.y);
    atomicAdd(&dst->z, v.z);
}
// Each lane owns one surfel. The prefix for pixel k passes from lane to lane.
// Emit one accumulated gradient per (tile,surfel) rather than per hit.
struct AdjPixel {
    float3 dc, dn;
    float D, ds, T, tail;
};
__device__ inline float prev(float x) { return __shfl_up_sync(0xffffffff, x, 1); }
template<bool EXT,bool N=false> __global__ void __launch_bounds__(32, 16)
    backwardCUDA(const __grid_constant__ Workspace w, TileGrid grid) {
    __shared__ AdjPixel pixels[BLOCK_SIZE];

    __shared__ float da[EXT ? BLOCK_SIZE : 1];
    int lane = threadIdx.x;

    for (int b = blockIdx.x; b < *w.nb; b += gridDim.x) {
        // Each lane visits all 64 pixels in a circular permutation.
        int tile = w.owner[b];
        if (tile < 0)
            continue;
        if(w.gate && !w.tile_active[tile]) continue;
        int view = tile >= w.nt;
        int2 range = w.range[tile];
        int lo = range.x + (b - w.bucket_end[tile]) * span;
        int width = min(span, range.y - lo);
        int i = surfel(w, lo + min(lane, width - 1)) + view * w.count;
        Plane f = w.frame[i];

        float3 nn={f.cx.z,f.cy.z,f.c0.z};
        nn=mul(nn,-copysignf(rsqrtf(inner(nn,nn)),f.c0.w));
        auto tilePos = tileCamera<false>(tile - view * w.nt, grid);
        int left = tilePos.tile_x * BLOCK_X, top = tilePos.tile_y * BLOCK_Y;
        float seedT = 0, seedTail = 0;
        int pitch = 2 * pixel2Rows(w.k.height) * w.k.width;
#pragma unroll
        for (int k = lane; k < BLOCK_SIZE; k += 32) {
            int x = left + k % BLOCK_X, y = top + k / BLOCK_X;
            AdjPixel t{};
            float alpha_grad=0;
            Prefix pp{};
            if (x < w.k.width && y < w.k.height) {
                int j = y * w.k.width + x, id = view * w.np + j;
                pp = loadPrefix<N>(w,b,k,x,y,view,range.x,lo);
                auto out = w.image + outputs * id;
                t.D = out[4];
                if constexpr(EXT) {
                    const float *go=w.views[view].z+(N?8:5)*j;
                    if constexpr(N) t.dn=read3(go+5);
                    t.dc=read3(go);
                    t.ds=out[3]>0 ? go[3]/out[3] : 0.f;
                    alpha_grad=go[4];
                } else {
                if constexpr(N) if(out[3]>=.5f){
                    auto obs=reinterpret_cast<const __half*>(w.views[view].normal)+3*j;
                    float3 ref={float(obs[0]),float(obs[1]),float(obs[2])};
                    float3 rendered=read3(out+6);
                    float inv=rsqrtf(fmaxf(inner(rendered,rendered),1e-12f));
                    float3 unit=mul(rendered,inv);
                    t.dn=mul(add(mul(unit,inner(unit,ref)),mul(ref,-1)),w.lambda_n*inv);
                }
                float a = out[3], gt = w.views[view].z[j];
                if (a >= .5f && gt > sensorMin && gt < 8.f) {
                    float e = t.D - gt;
                    t.ds = w.dep *
                           (w.huber > 0 ? fminf(w.huber, fmaxf(-w.huber, e))
                                        : float((e > 0) - (e < 0))) /
                           a;
                }
                auto dl = reinterpret_cast<const __half *>(w.dl) + packed(w, id);
                t.dc =
                    mul({__half2float(dl[0]), __half2float(dl[pitch]), __half2float(dl[2 * pitch])},
                        w.photo);
                }
                t.T = pp.t;
                t.tail = inner(t.dc, add(read3(out), mul(pp.rgb, -1))) +
                         t.ds * (t.D * (1 - pp.t) - pp.z);
                if constexpr(N) t.tail+=inner(t.dn,add(read3(out+6),mul(pp.normal,-1)));
                if constexpr(EXT) t.tail+=alpha_grad*(out[3]-(1-pp.t));
                if (k < 32 && 31 - k < width) {
                    auto seed = loadPrefix<N>(w,b,BLOCK_SIZE+k,x,y,view,range.x,lo+31-k);
                    seedT = seed.t;
                    seedTail = inner(t.dc, add(read3(out), mul(seed.rgb, -1))) +
                               t.ds * (t.D * (1 - seed.t) - seed.z);
                    if constexpr(N) seedTail+=inner(t.dn,add(read3(out+6),mul(seed.normal,-1)));
                    if constexpr(EXT) seedTail+=alpha_grad*(out[3]-(1-seed.t));
                }
            }
            if constexpr(EXT) da[k]=alpha_grad;
            pixels[k] = t;
        }
        __syncwarp();
        // At tick zero, lane l needs the forward prefix just before disk l
        // at pixel 31-l. Preload this in lane l-1 before the first prev().
        // From then on, lane zero injects the usual bucket prefix each tick.
        float trans = __shfl_sync(~0u, seedT, (30 - lane) & 31),
              tail = __shfl_sync(~0u, seedTail, (30 - lane) & 31);
        HitGrad g{};
        float3 gn{};
        bool live = false;
        float ifx = __frcp_rn(w.k.fx), ify = __frcp_rn(w.k.fy);
        float3 color = xyz3(f.rgba);
        float lim = 1.e-12f * (f.cx.z * f.cx.z + f.cy.z * f.cy.z + f.c0.z * f.c0.z);
#pragma unroll 4
        for (int tick = 0; tick < BLOCK_SIZE; tick++) {
            int k = (31 + tick - lane) & 63;
            AdjPixel a = pixels[k];
            float x = left + (k & (BLOCK_X - 1)), y = top + ((k & (BLOCK_SIZE - 1)) / BLOCK_X);
            Ray r = {x, y, (x - w.k.cx) * ifx, (y - w.k.cy) * ify};
            float den = f.c0.z + r.rx * f.cx.z + r.ry * f.cy.z;
            float au = f.c0.x + r.rx * f.cx.x + r.ry * f.cy.x;
            float av = f.c0.y + r.rx * f.cx.y + r.ry * f.cy.y;
            float dx = x - f.cx.w, dy = y - f.cy.w;
            float screen = (dx * dx + dy * dy) / sigma2;
            bool valid = den * den > lim;
            float inv = invFast(valid ? den : 1.f);
            float u = au * inv, v = av * inv, z = f.c0.w * inv;
            float disk = u * u + v * v;
            float rho = fminf(disk, screen);
            bool active = valid && z > near_z && rho <= support2;
            float alpha = fminf(.999f, f.rgba.w * __expf(-.5f * rho));
            alpha = active && alpha >= minAlpha ? alpha : 0.f;
            float feature = inner(a.dc, color) + a.ds * (z - a.D);
            if constexpr(N) feature+=inner(a.dn,nn);
            if constexpr(EXT) feature+=da[k];
            float T = prev(trans), rem = prev(tail);
            T = lane ? T : a.T;
            rem = lane ? rem : a.tail;
            float weight = T * alpha;
            float d = (T * feature - rem) * invFast(1.f - alpha) * (alpha >= .999f ? 0 : alpha);
            tail = rem - weight * feature;
            trans = T - weight;
            float ds = screen < disk ? 0.f : -d;
            float du = ds * u, dv = ds * v, dz = weight * a.ds;
            float3 dk = mul({du, dv, -(ds * disk + dz * z)}, inv);
            g.c0 = add(g.c0, dk);
            g.cx = add(g.cx, mul(dk, r.rx));
            g.cy = add(g.cy, mul(dk, r.ry));
            g.dd += dz * inv;
            float e = (d + ds) / sigma2;
            g.dx += e * dx;
            g.dy += e * dy;
            g.opacity += d;
            g.color = add(g.color, mul(a.dc, weight));
            if constexpr(N) gn=add(gn,mul(a.dn,weight));
            live |= weight > 0;
        }
        g.opacity *= 1.f - f.rgba.w;
        if (live && lane < width) {
            auto dst = w.grad + i;
            accumulate(&dst->c0, g.c0);
            accumulate(&dst->cx, g.cx);
            accumulate(&dst->cy, g.cy);
            atomicAdd(&dst->dd, g.dd);
            atomicAdd(&dst->dx, g.dx);
            atomicAdd(&dst->dy, g.dy);
            accumulate(&dst->color, mul(g.color, SH_C0));
            if constexpr(N) accumulate(w.normal_grad+i,gn);
            atomicAdd(&dst->opacity, g.opacity);
            atomicExch(w.live + i, 1u);
        }
        __syncwarp();
    }
}
} // namespace disc
