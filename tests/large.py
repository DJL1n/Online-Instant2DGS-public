"""Near-plane intersections, low-pass support and off-image centers."""

import numpy as np
import torch
from online import Mapper, Frame
from tests.ref_2dgs import render


def large():
    w, h = 160, 128
    k = (w, h, 133.0, 133.0, (w - 1) / 2, (h - 1) / 2)
    f = Frame(
        torch.zeros(3, h, w, dtype=torch.uint8),
        torch.full((h, w), 0.28),
        np.eye(4),
        133.0,
    )
    n = 6
    xx = [
        torch.tensor(
            [
                [0.0, 0.031, 0.114],
                [0.016, -0.02, 0.146],
                [-0.01, 0.01, 0.19],
                [0.08, 0.004, 0.25],
                [-0.29, 0.02, 0.33],
                [0.1, 0.1, 0.5],
            ]
        ),
        torch.tensor(
            [
                [0.04, 0.02],
                [0.075, 0.024],
                [0.08, 0.046],
                [0.021, 0.09],
                [0.065, 0.083],
                [0.12, 0.099],
            ]
        ).log(),
        torch.tensor(
            [
                [1.0, 0.02, 0.31, 0.07],
                [1.0, 0.0, -0.45, 0.18],
                [1.0, -0.15, 0.39, 0.076],
                [1.0, 0.25, 0.02, 0.65],
                [1.0, -0.16, 0.11, 0.02],
                [1.0, 0.18, 0.27, 0.06],
            ]
        ),
        torch.tensor([[-0.5], [0.45], [0.75], [-0.71], [0.6], [0.45]]),
        torch.arange(18).view(6, 3).float() / 18 - 0.5,
    ]
    ref = [x.double().requires_grad_() for x in xx]
    expected = render(k, ref)
    results = []
    for square in (False, True):
        m = Mapper(capacity=128, pairs=4096, export=True, square=square)
        m.setup(f)
        m.active.fill_(n)
        m.bound = n
        for t, u in zip(xx, m.x):
            u[:n].copy_(t)
        m.render(f)
        err = (m.image[0].cpu() - expected).abs().amax((0, 1))
        print("large FP64", square, err.tolist())
        assert max(err) < 1e-5
        results.append([u.cpu() for u in m.gradients([f], [1, 1, 0, 1])])
        assert not m.stats[0].item()
    e = [float((x - y).norm() / y.norm().clamp(min=1e-12)) for x, y in zip(*results)]
    print("large vs square", e)
    assert max(e) < 1e-5


if __name__ == "__main__":
    torch.set_num_threads(1)
    large()
