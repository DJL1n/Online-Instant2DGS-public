#pragma once
#include "rasterizer/phase.h"
#include "common/gaussian.cuh"
namespace disc {
__host__ __device__ inline float3 rot(const Pose &c, float3 a) {
    const float *r = c.r;
    return {r[0] * a.x + r[1] * a.y + r[2] * a.z, r[3] * a.x + r[4] * a.y + r[5] * a.z,
            r[6] * a.x + r[7] * a.y + r[8] * a.z};
}
__host__ __device__ inline float3 invrot(const Pose &c, float3 a) {
    const float *r = c.r;
    return {r[0] * a.x + r[3] * a.y + r[6] * a.z, r[1] * a.x + r[4] * a.y + r[7] * a.z,
            r[2] * a.x + r[5] * a.y + r[8] * a.z};
}
// Extremum of (P + B dot t)/(Z + C dot t), ||t|| <= 3.
// At tangency (P - x Z)^2 = 9 ||B - x C||^2. Union with screen filter.
__device__ inline float2 bounds(float p, float a, float b, float z, float uz, float vz, float focal,
                                float principal, float radius2) {
    float den = z * z - radius2 * (uz * uz + vz * vz);
    // If the support touches the near plane, its uncut projection may be unbounded.
    // Bound each numerator and the clipped positive denominator independently.
    // The low-pass disk is centered at p and remains part of the union.
    if (den <= near_z * (2.f * z - near_z)) {
        float rz = sqrtf(radius2 * (uz * uz + vz * vz));
        float rp = sqrtf(radius2 * (a * a + b * b));
        float lo = fmaxf(z - rz, near_z), hi = z + rz;
        float l = (p - rp) / (p - rp < 0 ? lo : hi);
        float h = (p + rp) / (p + rp > 0 ? lo : hi);
        float c = principal + focal * p / z, f = sqrtf(sigma2 * radius2);
        return {fminf(principal + focal * l, c - f) - .01f,
                fmaxf(principal + focal * h, c + f) + .01f};
    }
    // Shift coordinates by projected center before solving to avoid cancellation.
    float t = p / z, r = a - t * uz, s = b - t * vz;
    float h = -radius2 * (r * uz + s * vz) / den;
    float d = sqrtf(h * h + radius2 * (r * r + s * s) / den);
    float c = principal + focal * t, f = sqrtf(sigma2 * radius2);
    return {c + fminf(-f, (h - d) * focal) - .001f, c + fmaxf(f, (h + d) * focal) + .001f};
}
__device__ inline Frame makeFrame(Params x, int i, Camera k, Pose cam, int square) {
    Frame f{};
    f.p = add(rot(cam, read3(x.p + i * 3)), read3(cam.t));
    if (!(f.p.z > near_z))
        return f;
    Spin q(x.q + i * 4);
    float2 s = axesScale(x.s + i * axes);
    f.u = mul(rot(cam, q.rotate({1, 0, 0})), s.x);
    f.v = mul(rot(cam, q.rotate({0, 1, 0})), s.y);
    f.area = s.x * s.y;
    f.n = rot(cam, q.rotate({0, 0, 1}));
    if (inner(f.n, f.p) > 0)
        f.n = mul(f.n, -1);
    f.alpha = 1.f / (1.f + expf(-x.o[i]));
    if (f.alpha < minAlpha)
        return f;
    // Alpha >= minAlpha implies rho <= 2 log(alpha0 / minAlpha).
    // Round outward for FP32 exp/log. Keep the exact sample test in both passes.
    f.radius2 = square ? support2 : fminf(support2, 2.f * logf(f.alpha / minAlpha) + .001f);
    f.c = add({.5f, .5f, .5f}, mul(read3(x.c + i * 3), SH_C0));
    f.center = {k.cx + k.fx * f.p.x / f.p.z, k.cy + k.fy * f.p.y / f.p.z};
    float2 a = bounds(f.p.x, f.u.x, f.v.x, f.p.z, f.u.z, f.v.z, k.fx, k.cx, f.radius2);
    float2 b = bounds(f.p.y, f.u.y, f.v.y, f.p.z, f.u.z, f.v.z, k.fy, k.cy, f.radius2);
    if (square) {
        float h = fmaxf(fmaxf(f.center.x - a.x, a.y - f.center.x),
                        fmaxf(f.center.y - b.x, b.y - f.center.y));
        a = {f.center.x - h, f.center.x + h};
        b = {f.center.y - h, f.center.y + h};
    }
    if (a.y < 0 || a.x > k.width - 1 || b.y < 0 || b.x > k.height - 1)
        return f;
    f.rect = {__float2int_ru(fmaxf(0, a.x)) / BLOCK_X, __float2int_ru(fmaxf(0, b.x)) / BLOCK_Y,
              int(fminf(k.width - 1, a.y)) / BLOCK_X + 1,
              int(fminf(k.height - 1, b.y)) / BLOCK_Y + 1};
    return f;
}
// The w components pack d and projected center, respectively.
__device__ inline float3 xyz3(float4 v) { return {v.x, v.y, v.z}; }
__device__ inline float4 vec(float3 v, float s) { return {v.x, v.y, v.z, s}; }
struct Rows {
    float3 a, b, c;
};
__device__ inline Rows rows(float3 u, float3 v, float3 p) {
    return {{u.x, v.x, p.x}, {u.y, v.y, p.y}, {u.z, v.z, p.z}};
}
__device__ inline Plane factor(const Frame &f) {
    auto [r0, r1, r2] = rows(f.u, f.v, f.p);
    float3 c0 = wedge(r0, r1);
    return {vec(c0, inner(r2, c0)), vec(wedge(r1, r2), f.center.x), vec(wedge(r2, r0), f.center.y),
            vec(f.c, f.alpha)};
}
// Reduce all tiles before taking a single matrix VJP per visible disk and view.
__device__ inline Rows adjoint(const HitGrad &g, const Plane &f, Rows r, Camera k) {
    float3 g0 = add(g.c0, mul(r.c, g.dd));
    auto a = add(wedge(r.b, g0), wedge(g.cy, r.c));
    auto b = add(wedge(g0, r.a), wedge(r.c, g.cx));
    auto c = add(mul(xyz3(f.c0), g.dd), add(wedge(g.cx, r.b), wedge(r.a, g.cy)));
    float iz = 1.f / r.c.z;
    float x = g.dx * k.fx * iz, y = g.dy * k.fy * iz;
    a.z += x;
    b.z += y;
    c.z -= (x * r.a.z + y * r.b.z) * iz;
    return rows(a, b, c);
}
} // namespace disc
