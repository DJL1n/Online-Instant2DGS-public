#include "rasterizer/surfel_proj.cuh"
#include <cuda_fp16.h>
namespace disc {
using State = __half;
template<int N> __device__ inline void independent(float *x,State *st,int i,const float (&g)[N],
    float lr,float bias, unsigned *sat) {
    #pragma unroll
    for (int k=0;k<N;k++) {
        int t=i*N+k;
        float m=float(st[2*t])*(1.f/128),v=float(st[2*t+1])*(1.f/128);
        v*=v;
        m=__fmaf_rn(1.f-.6f,g[k],__fmul_rn(.6f,m));
        v=__fmaf_rn(1.f-.9985f,__fmul_rn(g[k],g[k]),__fmul_rn(.9985f,v));
        float root=sqrtApprox(v);
        // Same fixed, invertible binary scale for every disk; saturate only when storing.
        float a=m*128.f,b=root*128.f;
        if(fabsf(a)>65504.f || b>65504.f) {
            atomicAdd(sat,1u);
            a=copysignf(fminf(fabsf(a),65504.f),a);
            b=fminf(b,65504.f);
        }
        st[2*t]=State(a);st[2*t+1]=State(b);
        x[t]=__fsub_rn(x[t],__fmul_rn(__fmul_rn(lr,m),rcpApprox(__fmaf_rn(root,bias,1.e-8f))));
    }
}
struct Grad {
    float p[3], s[axes], q[4], o[1], c[3];
};
__device__ inline void axisAdjoint(Spin q, float3 e, float3 g, float &dw, float3 &dv) {
    float3 b = add(wedge(q.v, e), mul(e, q.w));
    float3 db = mul(wedge(g, q.v), 2);
    dw += inner(db, e);
    dv = add(dv, add(mul(wedge(b, g), 2), wedge(e, db)));
}
struct Twist { float3 t,phi; };
__device__ inline void reduce_pose(float *out,Twist a) {
    float g[6]={a.t.x,a.t.y,a.t.z,a.phi.x,a.phi.y,a.phi.z};
    #pragma unroll
    for(int k=0;k<6;++k) {
        #pragma unroll
        for(int delta=16;delta;delta/=2) g[k]+=__shfl_down_sync(0xffffffff,g[k],delta);
        if(!threadIdx.x && g[k]!=0) atomicAdd(out+k,g[k]);
    }
}
__device__ inline Grad complete(const Workspace &w, int i,Twist (&pose)[2]) {
    float2 s = axesScale(w.x.s + i * axes);
    Spin q(w.x.q + 4 * i);
    float3 u = mul(q.rotate({1, 0, 0}), s.x), v = mul(q.rotate({0, 1, 0}), s.y);
    float3 p = read3(w.x.p + 3 * i), dp{}, du{}, daxis_v{}, dc{},dn{};
    float op = 0;
    for (int b = 0; b < w.batch; b++) {
        int j = b * w.count + i;
        if (!w.live[j])
            continue;
        Pose cam = w.views[b].pose;
        auto ag = w.grad[j];
        Rows r = rows(rot(cam, u), rot(cam, v), add(rot(cam, p), read3(cam.t)));
        auto h = adjoint(ag, w.frame[j], r, w.k);
        auto xyz=rows(r.a,r.b,r.c);
        pose[b]={h.c,add(wedge(xyz.c,h.c),add(wedge(xyz.a,h.a),wedge(xyz.b,h.b)))};
        if (w.lambda_n>0) {
        float3 n=rot(cam,q.rotate({0,0,1}));
        float3 gn=mul(w.normal_grad[j],-copysignf(1.f,w.frame[j].c0.w));
        pose[b].phi=add(pose[b].phi,wedge(n,gn));
        dn=add(dn,invrot(cam,gn));
        }
        if(w.tracking) continue;
        du = add(du, invrot(cam, h.a));
        daxis_v = add(daxis_v, invrot(cam, h.b));
        dp = add(dp, invrot(cam, h.c));
        op += ag.opacity;
        dc = add(dc, ag.color);
    }
    if(w.tracking) return {};
    Grad g = {{dp.x, dp.y, dp.z}, {inner(du, u), inner(daxis_v, v)}, {}, {op}, {dc.x, dc.y, dc.z}};
    int major = s.y > s.x;
    float radius = fmaxf(s.x, s.y);
    if (w.scale && radius > w.limit)
        g.s[major] += w.scale * radius / *w.active;
    float dw = 0;
    float3 dv = {0, 0, 0};
    axisAdjoint(q, {1, 0, 0}, mul(du, s.x), dw, dv);
    axisAdjoint(q, {0, 1, 0}, mul(daxis_v, s.y), dw, dv);
    axisAdjoint(q,{0,0,1},dn,dw,dv);
    // 4DTAM polynomial pullback at the normalized world quaternion.
    if (w.radial) {
        g.q[0]=dw; g.q[1]=dv.x; g.q[2]=dv.y; g.q[3]=dv.z;
        return g;
    }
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
    bool live = i < (w.external_map ? w.count : *w.active) && (w.live[i] || (w.batch == 2 && w.live[i + w.count]));
    Grad g{};
    Twist pose[2]={};
    if(__any_sync(~0u,live)) {
        if(live) g=complete(w,i,pose);
        reduce_pose(w.dpose,pose[0]);
        if(w.batch==2) reduce_pose(w.dpose+6,pose[1]);
    }
    if(w.tracking) return;
    if constexpr (!optimize) {
        if (i < w.count) {
            put(w.dx.p, i, g.p);
            put(w.dx.s, i, g.s);
            put(w.dx.q, i, g.q);
            put(w.dx.o, i, g.o);
            put(w.dx.c, i, g.c);
        }
    } else {
        if (!live) return;
        // Keep the v2 clock for bias correction; the counters are telemetry only.
        w.updates[i]++;
        float bias=rsqrtf(1.f-powf(.9985f,float(w.step)));
        float lr=w.rate/(1.f-powf(.6f,float(w.step)));
        auto m=reinterpret_cast<State*>(w.moment);
        int n=w.capacity;
        independent(w.x.p,m,i,g.p,lr*w.geom*.00006f,bias,w.updates+n);
        independent(w.x.s,m+6*n,i,g.s,lr*w.geom*.004f,bias,w.updates+n);
        independent(w.x.q,m+10*n,i,g.q,lr*w.geom*.001f,bias,w.updates+n);
        independent(w.x.o,m+18*n,i,g.o,lr*.015f,bias,w.updates+n);
        independent(w.x.c,m+20*n,i,g.c,lr*.0025f,bias,w.updates+n);
    }
}
} // namespace disc
