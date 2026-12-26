#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include "common/formats.h"

namespace disc {
struct Params {
    float *p, *s, *q, *o, *c;
};
struct Frame {
    float3 p, u, v, n, c;
    float alpha, area, radius2;
    float2 center;
    int4 rect; // half-open tile range
};
struct Camera {
    int width, height;
    float fx, fy, cx, cy;
};
struct Prefix {
    float t;
    float3 rgb;
    float z;
};
struct Plane {
    float4 c0, cx, cy, rgba;
};
struct HitGrad {
    float3 c0, cx, cy;
    float dd, dx, dy;
    float opacity;
    float3 color;
};
struct Pose {
    float r[9], t[3];
};
struct View {
    Pose pose;
    const unsigned char *color;
    const float *z;
};
struct Workspace {
    Params x, dx;
    Camera k;
    int count, pairs, buckets, step;
    Plane *frame;
    uint64_t *keys, *order, *spare;
    void *sort_tmp;
    unsigned *pair_count;
    int2 *range;
    unsigned *bucket_end;
    int *owner;
    Prefix *prefix;
    float *image;
    unsigned short *pixels, *dl;
    float photo, dep, huber, scale, limit, rate;
    HitGrad *grad;
    unsigned *live;
    unsigned short *moment;
    signed char *exponent;
    int capacity, batch, nt, np;
    View views[2];
    unsigned *active, *nb;
    unsigned long long *stats;
    float geom;
    int auxiliary, square;
};
} // namespace disc
