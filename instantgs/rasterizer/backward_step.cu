#include "rasterizer/surfel_proj.cuh"
#include "training/adam.cuh"
namespace disc {
struct Grad {
    float p[3], s[axes], q[4], o[1], c[3];
};
__device__ inline void axisAdjoint(Spin q, float3 e, float3 g, float &dw, float3 &dv) {
    float3 b = add(wedge(q.v, e), mul(e, q.w));
    float3 db = mul(wedge(g, q.v), 2);
    dw += inner(db, e);
    dv = add(dv, add(mul(wedge(b, g), 2), wedge(e, db)));
}
__device__ inline Grad complete(const Workspace &w, int i) {
    float2 s = axesScale(w.x.s + i * axes);
    Spin q(w.x.q + 4 * i);
    float3 u = mul(q.rotate({1, 0, 0}), s.x), v = mul(q.rotate({0, 1, 0}), s.y);
    float3 p = read3(w.x.p + 3 * i), dp{}, du{}, daxis_v{}, dc{};
    float op = 0;
    for (int b = 0; b < w.batch; b++) {
        int j = b * w.count + i;
        if (!w.live[j])
            continue;
        Pose cam = w.views[b].pose;
        auto ag = w.grad[j];
        Rows r = rows(rot(cam, u), rot(cam, v), add(rot(cam, p), read3(cam.t)));
        auto h = adjoint(ag, w.frame[j], r, w.k);
        du = add(du, invrot(cam, h.a));
        daxis_v = add(daxis_v, invrot(cam, h.b));
        dp = add(dp, invrot(cam, h.c));
        op += ag.opacity;
        dc = add(dc, ag.color);
    }
    Grad g = {{dp.x, dp.y, dp.z}, {inner(du, u), inner(daxis_v, v)}, {}, {op}, {dc.x, dc.y, dc.z}};
    int major = s.y > s.x;
    float radius = fmaxf(s.x, s.y);
    if (radius > w.limit)
        g.s[major] += w.scale * radius / *w.active;
    float dw = 0;
    float3 dv = {0, 0, 0};
    axisAdjoint(q, {1, 0, 0}, mul(du, s.x), dw, dv);
    axisAdjoint(q, {0, 1, 0}, mul(daxis_v, s.y), dw, dv);
    float radial = q.w * dw + inner(q.v, dv);
    dv = mul(add(dv, mul(q.v, -radial)), q.inv);
    g.q[0] = (dw - q.w * radial) * q.inv;
    g.q[1] = dv.x;
    g.q[2] = dv.y;
    g.q[3] = dv.z;
    return g;
}
template <int N> __device__ inline void put(float *x, int i, const float (&g)[N]) {
    for (int j = 0; j < N; ++j)
        x[i * N + j] = g[j];
}
template <bool optimize>
__global__ void preprocessAndStepCUDA(const __grid_constant__ Workspace w) {
    int i = blockIdx.x * 32 + threadIdx.x;
    bool live = i < *w.active && (w.live[i] || (w.batch == 2 && w.live[i + w.count]));
    Grad g{};
    if (live)
        g = complete(w, i);
    if constexpr (!optimize) {
        if (i < w.count) {
            put(w.dx.p, i, g.p);
            put(w.dx.s, i, g.s);
            put(w.dx.q, i, g.q);
            put(w.dx.o, i, g.o);
            put(w.dx.c, i, g.c);
        }
    } else {
        __shared__ float stage[128];
        unsigned mask = __ballot_sync(0xffffffffu, live);
        AdamStep a{};
        a.adam_step = w.step;
        a.beta1 = .6f;
        a.beta2 = .9985f;
        a.eps = 1.e-8f;
        a.inv_bias_correction2_sqrt = rsqrtf(1.f - powf(a.beta2, float(w.step)));
        float rate = w.rate / (1.f - powf(a.beta1, float(w.step)));
        int n = w.capacity, stride = ((n + 31) / 32) * kGroupExponentBytes;
        auto e = w.exponent;
        auto m = w.moment;
        updateGroup(a, w.x.p, m, e, i, n, mask, g.p, stage, rate * w.geom * .00006f,
                    kAdamStreamXyz);
        updateGroup(a, w.x.s, m + 3 * n, e + stride, i, n, mask, g.s, stage, rate * w.geom * .004f,
                    kAdamStreamScale);
        updateGroup(a, w.x.q, m + 5 * n, e + 2 * stride, i, n, mask, g.q, stage,
                    rate * w.geom * .001f, kAdamStreamRotation);
        updateGroup(a, w.x.o, m + 9 * n, e + 3 * stride, i, n, mask, g.o, stage, rate * .015f,
                    kAdamStreamOpacity);
        updateGroup(a, w.x.c, m + 10 * n, e + 4 * stride, i, n, mask, g.c, stage, rate * .0025f,
                    kAdamStreamDc);
    }
}
} // namespace disc
