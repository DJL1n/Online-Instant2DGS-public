"""Batched world-coordinate vs independent differentiable camera chart."""

import torch
from online import Mapper
from tests.regression import frame, h, w, k
from tests.ref_2dgs import objective, render
from scipy.spatial.transform import Rotation


def camera_params(params, pose):
    xyz, logs, q, o, c = params
    rot = pose[:3, :3].T
    t = pose[:3, 3]
    q0 = torch.from_numpy(Rotation.from_matrix(rot).as_quat())
    v, r = q0[:3], q0[3]
    a, b = q[:, :1], q[:, 1:]
    quat = torch.cat(
        [
            r * a - (b * v).sum(1, keepdim=True),
            v * a + r * b + torch.linalg.cross(v.expand_as(b), b),
        ],
        1,
    )
    return [(xyz - torch.from_numpy(t)) @ torch.from_numpy(rot.T.copy()), logs, quat, o, c]


def rotated():
    torch.manual_seed(117)
    frames = [frame(1), frame(-2)]
    frames[1].depth[:, ::3] = 0
    m = Mapper(export=True, capacity=64, pairs=2048)
    m.setup(frames[0])
    n = 40
    m.bound = n
    m.active.fill_(n)
    p = torch.randn(n, 3) * 0.12
    p[:, 2] = torch.linspace(1.16, 1.83, n)
    q = torch.randn(n, 4) * 0.12
    q[:, 0] = 1
    xyz = [
        p,
        (0.07 + torch.rand(n, 2) * 0.08).log(),
        q,
        torch.randn(n, 1) - 1.2,
        torch.rand(n, 3) - 0.5,
    ]
    for u, v in zip(m.x, xyz):
        u[:n].copy_(v)
    for huber in (0, 0.03):
        params = [v.double().requires_grad_() for v in xyz]
        refs = [camera_params(params, f.pose) for f in frames]
        loss = sum(
            objective(cam, local, torch.zeros(h, w, 3), f.depth.double(), (0, 1, huber, 0, 0.015))
            for cam, local, f in zip([k, k], refs, frames)
        ) / (2 * w * h)
        reference = torch.autograd.grad(loss, params)
        g = m.gradients(frames, [0, 1, huber, 0])
        errs = [
            float((a.cpu() - b).norm() / b.norm().clamp(min=1e-12)) for a, b in zip(g, reference)
        ]
        print("rotated B2 depth", huber, errs)
        assert max(errs) < 1.0e-5
        for i, r in enumerate(refs):
            torch.testing.assert_close(
                m.image[i].cpu().double(), render(k, r), rtol=0.0, atol=1.0e-5
            )
    assert m.stats[0] == 0


def bounds():
    for cap, pairs in [(16, 4096), (512, 1)]:
        m = Mapper(1, capacity=cap, pairs=pairs)
        m.push(frame(0))
        m.ready.synchronize()
        try:
            m.check()
        except OverflowError:
            pass
        else:
            raise AssertionError("silent truncation")
    m = Mapper(steps=1, capacity=2048, pairs=50000)
    f = frame(0)
    f.depth.zero_()
    m.push(f)
    m.ready.synchronize()
    assert m.check() == 0
    for i in range(18):
        m.push(frame(i % 2))
    m.ready.synchronize()
    assert m.check() > 0 and m.graph_stats[1] == 2
    print("async FIFO and overflow OK", m.graph_stats)


if __name__ == "__main__":
    rotated()
    bounds()
