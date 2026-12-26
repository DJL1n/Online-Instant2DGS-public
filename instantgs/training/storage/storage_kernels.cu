#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include "rasterizer/surfel_proj.cuh"
namespace disc {
struct Eligible {
    int nx, width;
    const float *depth, *prior;
    __device__ int pixelID(int j) const { return (1 + 3 * (j / nx)) * width + 1 + 3 * (j % nx); }
    __device__ bool operator()(int j) const {
        int id = pixelID(j);
        float d = depth[id];
        return d > sensorMin && d < 8 && (!prior || prior[id * outputs + 3] < .65f);
    }
};
cudaError_t compactSeeds(void *temp, size_t &bytes, int n, int *ids, int *count, Eligible ok,
                         cudaStream_t stream) {
    return cub::DeviceSelect::If(temp, bytes, cub::CountingInputIterator<int>(0), ids, count, n, ok,
                                 stream);
}
__global__ void liftSeeds(const __grid_constant__ Workspace w, Eligible ok, const int *ids,
                          const int *n, int *born, int serial) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = *w.active + j;
    if (j >= *n || i >= w.capacity)
        return;
    View view = w.views[0];
    Camera k = w.k;
    int id = ok.pixelID(ids[j]);
    float x = (id % k.width - k.cx) / k.fx, y = (id / k.width - k.cy) / k.fy;
    auto d = view.z + id;
    float z = *d;
    float3 p = invrot(view.pose, add({x * z, y * z, z}, mul(read3(view.pose.t), -1)));
    float dx = 0, dy = 0;
    if (fabsf(d[-1] - z) < .05f && fabsf(d[1] - z) < .05f && fabsf(d[-k.width] - z) < .05f &&
        fabsf(d[k.width] - z) < .05f) {
        dx = (d[1] - d[-1]) * .5f;
        dy = (d[k.width] - d[-k.width]) * .5f;
    }
    float3 a = invrot(view.pose, {-dx,-dy*(k.fy/k.fx),z/k.fx+x*dx+y*dy*(k.fy/k.fx)});
    a = mul(a, copysignf(rsqrtf(inner(a, a)), a.z));
    float l = rsqrtf(2 + 2 * a.z);
    auto u = w.x;
    born[i] = serial;
    reinterpret_cast<float3 *>(u.p)[i] = p;
    reinterpret_cast<float4 *>(u.q)[i] = {(1 + a.z) * l, -a.y * l, a.x * l, 0};
    u.s[2 * i + 1] = logf(2.55f * z / k.fy);
    u.s[2 * i] = logf(2.55f * z / k.fx);
    u.o[i] = 1.4f;
    for (int c = 0; c < 3; c++)
        u.c[3 * i + c] = (view.color[c * w.np + id] / 255.f - .5f) / SH_C0;
}
__global__ void commitSeeds(const __grid_constant__ Workspace w, const int *n) {
    unsigned a = *w.active + *n;
    if (a > w.capacity)
        w.stats[0] = 2;
    *w.active = min(a, (unsigned)w.capacity);
    w.stats[4] = *w.active;
}
__global__ void correctCUDA(const __grid_constant__ Workspace w, int *born, int id, Pose delta,
                            float4 dq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *w.active || born[i] != id)
        return;
    auto p = reinterpret_cast<float3 *>(w.x.p);
    auto q = reinterpret_cast<float4 *>(w.x.q);
    p[i] = add(rot(delta, p[i]), read3(delta.t));
    float4 z = q[i];
    float3 a = {dq.y, dq.z, dq.w}, b = {z.y, z.z, z.w};
    float3 v = add(add(mul(b, dq.x), mul(a, z.x)), wedge(a, b));
    q[i] = {dq.x * z.x - inner(a, b), v.x, v.y, v.z};
}
} // namespace disc
