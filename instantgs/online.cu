#include "common/launch_graph.h"
#include "training/loss.h"
#include "training/storage/storage_kernels.cu"
#include "rasterizer/binning.cu"
#include "rasterizer/forward.cu"
#include "rasterizer/geometry.cu"
#include "rasterizer/backward.cu"
#include "rasterizer/backward_step.cu"
#include <stdexcept>
#include <string>
namespace disc {
void check(cudaError_t e) {
    if (e)
        throw std::runtime_error(cudaGetErrorString(e));
}
struct Engine {
    Workspace base{};
    launch_graph::Graph graph;
    cudaStream_t stream;
    int nx, ns, *ids, *n, *born;
    void *temp;
    size_t bytes = 0;
    int step = 0;
    // Size query and pointer binding use the same 256-byte aligned arena layout.
    size_t layout(void *buf) {
        auto &w = base;
        size_t total = 0;
        auto take = [&](auto &p, size_t count) {
            using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
            p = (T *)((uintptr_t)buf + total);
            total = (total + count * sizeof(T) + 255) & ~size_t(255);
        };
        int c = w.capacity, nt = w.nt * 2, m = w.pairs;
        nx = (w.k.width) / 3;
        ns = nx * (w.k.height / 3);
        w.buckets = nt + (m + 31) / 32;
        take(w.frame, 2 * c);
        take(w.grad, 2 * c);
        take(w.live, 2 * c);
        take(w.range, nt);
        take(w.bucket_end, nt);
        take(w.order, m);
        take(w.owner, w.buckets);
        // Sort input and ping-pong scratch die before the first prefix store.
        // The final sorted order and persistent radix metadata are separate.
        size_t start = total;
        take(w.keys, m);
        take(w.spare, m);
        size_t end = total;
        total = start;
        take(w.prefix, size_t(w.buckets) * prefixStride);
        total = std::max(total, end);
        take(w.pixels, 12 * pixel2Rows(w.k.height) * w.k.width);
        take(w.dl, 12 * pixel2Rows(w.k.height) * w.k.width);
        take(ids, ns);
        take(n, 1);
        take(born, c);
        take(w.nb, 1);
        take(w.pair_count, 1);
        unsigned char *tmp;
        take(tmp, radix_sort::tempBytes(m, radix_sort::passes(24, 64)));
        w.sort_tmp = tmp;
        if (!buf)
            check(compactSeeds(nullptr, bytes, ns, nullptr, nullptr, {}, stream));
        take(tmp, bytes);
        temp = tmp;
        return total;
    }
    void launch(Workspace w, int mode) {
        bool train = mode != 0;
        w.auxiliary = mode == 2;
        launch_graph::List list;
        int nt = w.nt * w.batch;
        auto grid = tileGrid(w.k.width, w.k.height);
        auto sort = radix_sort::bindScratch(w.sort_tmp, w.pairs, 24, 64);
        auto plan = radix_sort::clearPlan(sort);
        list.add(resetCUDA, (std::max((unsigned)nt, plan.head_words) + 255) / 256, 256, 0, w, plan);
        list.add(projectCUDA, dim3((w.count + 127) / 128, w.batch), 128, 0, w);
        list.add(countCUDA, 1, 1, 0, w, train);
        radix_sort::record(list, sort, w.keys, w.order, w.spare, w.pairs, w.pair_count, 24, 64);
        list.add(rangesCUDA, 768, 256, 0, w);
        if (train) {
            list.add(renderCUDA, nt, BLOCK_SIZE, 0, w, grid);
            const uint8_t *targets[] = {w.views[0].color, w.views[1].color};
            recordLoss(list.recs[list.count++], (const __half2 *)w.pixels, targets, (__half2 *)w.dl,
                       w.batch, 3, w.k.height, w.k.width, .0001f, .0009f, .8f, .2f, 6.f);
            list.add(backwardCUDA, 1640, 32, 0, w, grid);
            list.add(mode == 1 ? preprocessAndStepCUDA<true> : preprocessAndStepCUDA<false>,
                     (w.count + 31) / 32, 32, 0, w);
        } else
            list.add(queryCUDA, nt, BLOCK_SIZE, 0, w, grid);
        check(graph.launch(list, stream));
    }
    void run(View *views, int nv, int bound, int serial, int it, int mode, float *cfg) {
        Workspace w = base;
        w.count = bound;
        w.batch = 1;
        w.views[0] = views[0];
        if (!mode) {
            launch(w, 0);
            return;
        }
        // A nonnegative serial starts a frame. Negative values request an isolated VJP or Adam
        // test.
        if (serial >= 0) {
            if (serial)
                launch(w, 0);
            Eligible ok{nx, w.k.width, views[0].z, serial ? w.image : nullptr};
            check(compactSeeds(temp, bytes, ns, ids, n, ok, stream));
            liftSeeds<<<(ns + 255) / 256, 256, 0, stream>>>(w, ok, ids, n, born, serial);
            commitSeeds<<<1, 1, 0, stream>>>(w, n);
            check(cudaPeekAtLastError());
        }
        w.batch = nv == 1 ? 1 : 2;
        w.rate = 1;
        w.photo = cfg[0] / (w.batch * pixelGradientScale(w.np));
        w.dep = cfg[1] / (w.batch * w.np);
        w.huber = cfg[2];
        w.scale = cfg[3];
        w.limit = .015f;
        for (int j = 0; j < it; j++) {
            if (nv > 1)
                w.views[1] = views[1 + j % (nv - 1)];
            w.geom = j < (serial == 0 ? 1 : 11) ? 1.1f : (serial > 0 && j >= 15 ? .02f : .2f);
            w.step = mode == 1 ? ++step : step + 1;
            launch(w, mode);
        }
    }
};
} // namespace disc
using namespace disc;
extern "C" void destroy(Engine *e) { delete e; }
extern "C" const char *execute(Engine **handle, int op, void **p, int *d, float *f, disc::View *v,
                               long long *result, cudaStream_t stream) {
    static thread_local std::string err;
    try {
        if (op == -1)
            *handle = new Engine{};
        auto &e = **handle;
        auto &w = e.base;
        if (op == -1) {
            e.stream = stream;
            w.k = {d[0], d[1], f[0], f[0], (d[0] - 1) * .5f, (d[1] - 1) * .5f};
            w.capacity = d[2];
            w.pairs = d[3];
            w.nt = tiles(w.k);
            w.np = d[0] * d[1];
            w.square = d[4];
            result[0] = e.layout(nullptr);
        } else if (op == -2) {
            auto params = [&](int i) {
                return Params{(float *)p[i], (float *)p[i + 1], (float *)p[i + 2],
                              (float *)p[i + 3], (float *)p[i + 4]};
            };
            w.x = params(0);
            w.dx = params(5);
            w.image = (float *)p[10];
            w.moment = (unsigned short *)p[11];
            w.exponent = (signed char *)p[12];
            w.active = (unsigned *)p[13];
            w.stats = (unsigned long long *)p[14];
            e.layout(p[15]);
            result[0] = reinterpret_cast<char *>(w.dl) - reinterpret_cast<char *>(p[15]);
            check(cudaMemsetAsync(
                w.sort_tmp, 0, radix_sort::tempBytes(w.pairs, radix_sort::passes(24, 64)), stream));
        } else {
            if (stream != e.stream)
                throw std::runtime_error("engine stream changed");
            if (op == 3) {
                correctCUDA<<<(d[1] + 255) / 256, 256, 0, stream>>>(w, e.born, d[2], v->pose,
                                                                    {f[0], f[1], f[2], f[3]});
                check(cudaPeekAtLastError());
            } else
                e.run(v, d[0], d[1], d[2], d[3], op, f);
            result[0] = e.graph.launches;
            result[1] = e.graph.builds;
            result[2] = e.graph.updates;
        }
        return nullptr;
    } catch (const std::exception &x) {
        err = x.what();
        return err.c_str();
    }
}
// Host reprojection on sparse CPU depth. No device reads or stream waits.
extern "C" int bestHistory(disc::View *frames, int n, int w, int h, float focal) {
    auto cur = frames[0];
    int hits[48] = {}, total = 0;
    if (n > 48)
        return -1;
    for (int y = 16; y < h; y += 32)
        for (int x = 16; x < w; x += 32) {
            float d = cur.z[y * w + x];
            if (!(d > .1f && d < 8))
                continue;
            auto t = cur.pose.t;
            float3 p = invrot(cur.pose, {(x + .5f - w * .5f) * d / focal - t[0],
                                         (y + .5f - h * .5f) * d / focal - t[1], d - t[2]});
            ++total;
            for (int i = 0; i < n; i++) {
                const auto &view = frames[i + 1];
                auto q = rot(view.pose, p);
                auto a = view.pose.t;
                float z = q.z + a[2];
                if (z <= .1f)
                    continue;
                int u = floorf((q.x + a[0]) * focal / z + w * .5f),
                    v = floorf((q.y + a[1]) * focal / z + h * .5f);
                if (u >= 0 && u < w && v >= 0 && v < h &&
                    fabsf(view.z[v * w + u] - z) < .04f + .02f * z)
                    hits[i]++;
            }
        }
    int k = 0;
    for (int i = 1; i < n; i++)
        if (hits[i] > hits[k])
            k = i;
    return total >= 24 && hits[k] * 10 >= 3 * total ? k : -1;
}

// Runtime occupancy bound for the exact kernel loaded by the mapper.
extern "C" int backwardResources(int *out) {
    cudaFuncAttributes attr{};
    int blocks = 0;
    auto status = cudaFuncGetAttributes(&attr, disc::backwardCUDA);
    if (status != cudaSuccess)
        return int(status);
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, disc::backwardCUDA, 32, 0);
    if (status != cudaSuccess)
        return int(status);
    out[0] = attr.numRegs;
    out[1] = int(attr.localSizeBytes);
    out[2] = int(attr.sharedSizeBytes);
    out[3] = blocks;
    return 0;
}
