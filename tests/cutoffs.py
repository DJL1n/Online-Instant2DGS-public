"""Observations keep the sensor range; both projected centers and hits use z>0.2."""

import ctypes
import numpy as np
import torch
from online import lib, Frame, Mapper
from tests.ref_2dgs import render


def resources():
    values = (ctypes.c_int * 4)()
    lib.backwardResources.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.backwardResources.restype = ctypes.c_int
    assert lib.backwardResources(values) == 0
    regs, local, shared, blocks = values
    print("backward regs/local/shared/resident-block-limit", list(values))
    assert 0 < regs <= 128 and local == 0
    if torch.cuda.get_device_capability() == (8, 6):
        assert blocks == 16


def cutoffs():
    # Odd, partial tiles exercise invalid lanes in the circular traversal.
    w, h, f = 41, 27, 38.0
    cam = (w, h, f, f, (w - 1) / 2, (h - 1) / 2)
    frame = Frame(
        torch.zeros(3, h, w, dtype=torch.uint8), torch.ones(h, w), np.eye(4), f
    )
    m = Mapper(capacity=128, pairs=8192, export=True)
    m.setup(frame)
    for z, alpha, tilt, visible in [
        (0.199, 0.75, 0, False),
        (0.201, 0.75, 0, True),
        (0.5, 0.0038, 0, False),
        (0.5, 0.00392, 0, True),
        (0.21, 0.65, 0.32, True),
    ]:
        values = [
            torch.tensor([[0.0, 0.0, z]]),
            torch.tensor([[0.029, 0.022]]).log(),
            torch.tensor([[1.0, 0.0, tilt, 0.0]]),
            torch.tensor([[alpha]]).logit(),
            torch.tensor([[0.1, 0.3, -0.1]]),
        ]
        m.bound = 1
        m.active.fill_(1)
        for dst, src in zip(m.x, values):
            dst[:1].copy_(src)
        ref = [t.double().requires_grad_() for t in values]
        target = render(cam, ref)
        m.render(frame)
        assert bool((target[..., 3] > 0).any()) == visible
        torch.testing.assert_close(
            m.image[0].cpu().double(), target, atol=1.0e-5, rtol=0.0
        )
        g = m.gradients([frame], [1, 0, 0, 0])
        assert all(bool(torch.isfinite(v).all()) for v in g)
        assert bool(g[-1].abs().sum() > 0) == visible
        if not visible:
            assert all(not torch.count_nonzero(v) for v in g)
        else:
            assert (m.image[0, ..., 4][m.image[0, ..., 3] > 0] > 0.2).all()
    print("alpha and near-plane cutoffs OK")
