"""Huang et al. 2024, sections 4-5. Dense differentiable FP64 oracle.
No CUDA operators, no tile culling. Quaternions use wxyz, opacity is a logit.
"""

import math
import torch

C0 = 1 / math.sqrt(4 * math.pi)


def chart(params, polynomial=False):
    p, s, q, op, dc = params
    if any(t.dtype != torch.float64 for t in params):
        raise TypeError("reference requires FP64")
    w, x, y, z = (
        q if polynomial else q / torch.linalg.vector_norm(q, dim=1, keepdim=True)
    ).unbind(1)
    u = torch.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1
    )
    v = torch.stack(
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1
    )
    n = torch.linalg.cross(u, v)
    n = torch.where((p * n).sum(1, keepdim=True) > 0, -n, n)
    return (
        p,
        u * s[:, 0:1].exp(),
        v * s[:, 1:2].exp(),
        n,
        op.sigmoid().flatten(),
        0.5 + C0 * dc,
    )


def bbox(camera, params):
    """Solve the projected disk tangency quadratic in unshifted coordinates."""
    width, height, fx, fy, cx, cy = camera
    p, u, v, *_ = chart(params)
    z = p[:, 2]
    A = z.square() - 9 * (u[:, 2].square() + v[:, 2].square())

    def interval(axis, f, c, size):
        h = z * p[:, axis] - 9 * (u[:, axis] * u[:, 2] + v[:, axis] * v[:, 2])
        b = p[:, axis].square() - 9 * (u[:, axis].square() + v[:, axis].square())
        d = (h.square() - A * b).clamp_min(0).sqrt()
        mid = f * p[:, axis] / z + c
        lo = torch.minimum(f * (h - d) / A + c, mid - 3 / math.sqrt(2))
        hi = torch.maximum(f * (h + d) / A + c, mid + 3 / math.sqrt(2))
        return torch.where(A > 1e-6 * z * z, lo, 0.0), torch.where(
            A > 1e-6 * z * z, hi, float(size - 1)
        )

    x0, x1 = interval(0, fx, cx, width)
    y0, y1 = interval(1, fy, cy, height)
    return torch.stack([x0, y0, x1, y1], 1)


def render(camera, params, details=False, polynomial=False):
    W, H, fx, fy, cx, cy = camera
    p, u, v, n, op, color = chart(params, polynomial)
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=p.dtype, device=p.device),
        torch.arange(W, dtype=p.dtype, device=p.device),
        indexing="ij",
    )
    X = torch.stack([u, v, p], 2)

    def plane(axis, r):
        return X[:, None, None, axis, :] - X[:, None, None, 2, :] * r[..., None]

    line = torch.linalg.cross(plane(0, (xx - cx) / fx), plane(1, (yy - cy) / fy))
    den = line[..., 2]
    ok = den.abs() > 1e-6 * params[1].sum(1).exp()[:, None, None]
    a, b = (line[..., :2] / torch.where(ok, den, 1.0)[..., None]).unbind(-1)
    Z = p[:, 2, None, None]
    z = Z + u[:, 2, None, None] * a + v[:, 2, None, None] * b
    center = p[:, :2] / torch.where(p[:, 2:3] > 0.2, p[:, 2:3], 1.0)
    dx = xx - cx - fx * center[:, 0, None, None]
    dy = yy - cy - fy * center[:, 1, None, None]
    disk = a * a + b * b
    screen = 2 * (dx * dx + dy * dy)
    rho = torch.minimum(disk, screen)
    valid = ok & (Z > 0.2) & (z > 0.2) & (rho <= 9)
    raw = op[:, None, None] * torch.exp(-0.5 * rho)
    valid = valid & (raw >= 1.0 / 256)
    alpha = torch.where(valid, raw, 0.0).clamp_max(0.999)
    ids = p[:, 2].argsort(stable=True)
    a = alpha[ids]
    T = torch.cat([torch.ones_like(a[:1]), (1 - a).cumprod(0)[:-1]])
    weights = T * a
    A = weights.sum(0)

    def blend(data):
        return torch.einsum("nhw,nc->hwc", weights, data[ids])

    D = (weights * z[ids]).sum(0) / torch.where(A > 0, A, 1.0)
    cdf = weights.cumsum(0)
    crossed = cdf >= 0.5
    idx = crossed.long().argmax(0, keepdim=True)
    med = torch.where(crossed.any(0), z[ids].gather(0, idx)[0], 0.0)
    out = torch.cat(
        [blend(color), A[..., None], D[..., None], med[..., None], blend(n)], -1
    )
    if details:
        return out, valid, screen < disk
    return out


def objective(camera, params, rgb, obs, weights):
    photo, depth, delta, scale, limit = weights
    out, valid, _ = render(camera, params, True)
    mask = (obs > 0.1) & (obs < 8) & (out[..., 3] >= 0.5)
    err = (out[..., 4][mask] - obs[mask]).abs()
    depth_term = (
        err
        if not delta
        else torch.where(err <= delta, err.square() / 2, delta * (err - delta / 2))
    )
    long_axis = params[1].amax(1).exp()
    penalty = torch.relu(long_axis - limit)[valid.any((1, 2))].sum()
    return (
        0.5 * photo * (out[..., :3] - rgb).square().sum()
        + depth * depth_term.sum()
        + scale * penalty
    )
