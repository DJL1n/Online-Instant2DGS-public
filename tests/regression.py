"""Coverage of two-camera VJPs, Adam, warm graph reuse and a pose correction."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from online import Mapper, Frame
from tests.ref_2dgs import objective, render

torch.manual_seed(28)
torch.set_num_threads(1)
h, w = 32, 48
k = (w, h, 41.0, 41.0, (w - 1) / 2, (h - 1) / 2)


def frame(i):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec([0.02 * i, -0.031 * i, 0.04 * i]).as_matrix()
    pose[0, 3] = 0.025 * i
    return Frame(
        torch.randint(256, (3, h, w), dtype=torch.uint8),
        torch.rand(h, w) * 0.2 + 1.4,
        pose,
        k[2],
    )


def compare():
    a, b = frame(0), frame(1)
    m = Mapper(capacity=256, pairs=1024, export=True)
    m.setup(a)
    n = 40
    m.bound = n
    m.active.fill_(n)
    p = 0.08 * torch.randn(n, 3)
    p[:, 2] = torch.linspace(1.33, 1.66, n)
    q = torch.randn(n, 4) * 0.15
    q[:, 0] = 1
    xx = [
        p,
        (torch.rand(n, 2) * 0.06 + 0.08).log(),
        q,
        torch.randn(n, 1) - 1.6,
        torch.rand(n, 3) - 0.5,
    ]
    ref = [t.double().requires_grad_() for t in xx]
    for u, t in zip(m.x, xx):
        u[:n].copy_(t)
    m.render(a)
    err = (m.image[0].cpu() - render(k, ref)).abs().amax((0, 1))
    print("FP64 forward", err.tolist())
    assert max(err) < 1.0e-5
    y = objective(
        k, ref, torch.zeros(h, w, 3), a.depth.double(), (0, 1.0, 0, 0, 0.015)
    ) / (w * h)
    oracle = torch.autograd.grad(y, ref)
    d = m.gradients([a], [0, 1, 0, 0])
    rel = [
        float((u.cpu() - v).norm() / v.norm().clamp(min=1e-10))
        for u, v in zip(d, oracle)
    ]
    print("depth rel", rel)
    assert max(rel) < 1.0e-5
    # Test the rasterizer VJP with the exact FP16 coefficients from the upstream loss.
    # Do not attribute upstream FP16 rounding to a geometry derivative.
    for depth, scale in [(0, 0), (1, 1)]:
        got = m.gradients([a], [1, depth, 0, scale])
        start = m.loss_offset
        raw = m.arena[start : start + 2 * 3 * h * w].view(torch.float16).cpu().double()
        # The InstantGS loss stores adjacent vertical pixels as half2, with a power of 2 gain.
        gain = 2 ** max(0, (h * w).bit_length() - 1 - 8)
        cot = raw.reshape(3, h // 2, w, 2).permute(1, 3, 2, 0).reshape(h, w, 3) / gain
        out, valid, screen = render(k, ref, True)
        loss = (out[..., :3] * cot).sum()
        if depth:
            loss += objective(
                k, ref, torch.zeros(h, w, 3), a.depth.double(), (0, 1, 0, 0, 0.015)
            ) / (w * h)
        if scale:
            loss += (
                torch.relu(ref[1].amax(1).exp() - 0.015)[valid.any((1, 2))].sum() / n
            )
        truth = torch.autograd.grad(loss, ref)
        errors = [
            float((u.cpu() - v).norm() / v.norm().clamp(min=1e-12))
            for u, v in zip(got, truth)
        ]
        print("FP64 RGB VJP + depth/scale", depth, scale, errors)
        assert max(errors) < 1.0e-5

    def vjp(fs):
        return [t.clone() for t in m.gradients(fs)]

    ga, gb, g = vjp([a]), vjp([b]), vjp([a, b])
    e = [float(((x + y) * 0.5 - z).norm() / z.norm()) for x, y, z in zip(ga, gb, g)]
    print("B2 mean / B1", e)
    assert max(e) < 1.0e-5
    m.gradients([a, b], update=True)
    for t, u, grad, lr in zip(
        xx, m.x, g, [0.00006 * 1.1, 0.004 * 1.1, 0.001 * 1.1, 0.015, 0.0025]
    ):
        delta = t - u[:n].cpu()
        exp = lr * grad.cpu() / (grad.cpu().abs() + 1.0e-8)
        torch.testing.assert_close(delta, exp, rtol=0.004, atol=1e-6)
    assert m.moment.any() and m.stats[0] == 0


def lifecycle():
    m = Mapper(steps=2, capacity=8192, pairs=50000)
    for i in range(16):
        m.push(frame(i % 2))
        torch.cuda.synchronize()
        assert m.check() > 0
        if not i:
            n = m.check()
        if i == 1:
            builds = m.graph_stats[1]
        if i > 1:
            assert m.graph_stats[1] == builds
    before = [x.clone() for x in [m.moment, m.exp, *m.x]]
    ptrs = [x.data_ptr() for x in m.x]
    dst = frame(2).pose
    m.correct({0: dst})
    from online import view

    assert bytes(m.bank[0][2]) == bytes(view(m.bank[0][1]))
    assert ptrs == [x.data_ptr() for x in m.x]
    assert torch.equal(before[0], m.moment) and torch.equal(before[1], m.exp)
    r = torch.tensor(dst[:3, :3], device="cuda", dtype=torch.float)
    t = torch.tensor(dst[:3, 3], device="cuda", dtype=torch.float)
    torch.testing.assert_close(m.x[0][:n], before[2][:n] @ r.T + t)

    def matrix(q):
        return Rotation.from_quat(q[:n].cpu().numpy()[:, [1, 2, 3, 0]]).as_matrix()

    np.testing.assert_allclose(
        matrix(m.x[2]), dst[:3, :3] @ matrix(before[4]), atol=1e-6
    )
    for x, y in zip(m.x, before[2:]):
        assert torch.equal(x[n : m.check()], y[n : m.check()])
    m.render(frame(0))
    m.push(frame(0))
    torch.cuda.synchronize()
    assert m.stats[0] == 0 and m.graph_stats[1] == builds
    print("cold", m.graph_stats, "delta", m.graph_stats[1] - builds, m.stats.tolist())


def full():
    from tests.online_edges import rotated, bounds
    from tests.large import large
    from tests.cutoffs import resources, cutoffs

    resources()
    compare()
    cutoffs()
    lifecycle()
    rotated()
    large()
    bounds()


if __name__ == "__main__":
    full()
