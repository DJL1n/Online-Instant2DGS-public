#pragma once
#include "rasterizer/surfel_proj.cuh"
namespace disc {
struct Ray {
    float x, y, rx, ry;
};
__device__ inline Ray ray(Camera k, int x, int y) {
    return {float(x), float(y), (x - k.cx) * __frcp_rn(k.fx), (y - k.cy) * __frcp_rn(k.fy)};
}
__device__ __forceinline__ float invFast(float x) {
    float v;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(v) : "f"(x));
    return v;
}
struct Sample {
    float u, v, invDet, z, alpha, g;
    bool screen;
};
__device__ __forceinline__ Sample sample(const Plane &f, Ray r) {
    Sample s{};
    float a = f.c0.x + r.rx * f.cx.x + r.ry * f.cy.x;
    float b = f.c0.y + r.rx * f.cx.y + r.ry * f.cy.y;
    float den = f.c0.z + r.rx * f.cx.z + r.ry * f.cy.z;
    float dx = r.x - f.cx.w, dy = r.y - f.cy.w;
    float screen = (dx * dx + dy * dy) / sigma2;
    float det2 = den * den;
    float area2 = f.c0.z * f.c0.z + f.cx.z * f.cx.z + f.cy.z * f.cy.z;
    bool valid = det2 > 1.e-12f * area2;
    s.invDet = invFast(valid ? den : 1.f);
    s.z = f.c0.w * s.invDet;

    s.u = a * s.invDet;
    s.v = b * s.invDet;
    float disk = s.u * s.u + s.v * s.v;
    s.screen = screen < disk;
    s.g = __expf(-.5f * fminf(screen, disk));
    s.alpha = fminf(.999f, f.rgba.w * s.g);
    if (!valid || s.alpha < minAlpha || !(s.z > near_z) || fminf(screen, disk) > support2)
        s.alpha = 0;
    return s;
}
} // namespace disc
