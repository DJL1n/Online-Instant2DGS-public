"""End-to-end external API, camera and slot lifetime checks."""

from dataclasses import replace

import torch

from online import Mapper
from tests.online_edges import camera_params
from tests.ref_2dgs import render
from tests.regression import frame, h, w


def expect(kind, f):
    try:
        f()
    except kind:
        return
    raise AssertionError("missing guard")


def compare():
    torch.manual_seed(719)
    fs = [replace(frame(i % 3), fy=32.5, cx=20.125, cy=17.875) for i in range(8)]
    cam = (w, h, *fs[0].intrinsics)
    n = 40
    p = 0.05 * torch.randn(n, 3)
    p[:, 2] = torch.linspace(1.2, 1.8, n)
    q = torch.randn(n, 4) * 0.12
    q[:, 0] = 1.25
    sizes = 0.07 + 0.04 * torch.rand(n, 2)
    sizes[::6] = 0.006
    params = [
        t.cuda() for t in (p, sizes.log(), q, torch.randn(n, 1) - 1.3, torch.rand(n, 3) - 0.5)
    ]
    m = Mapper(capacity=97, pairs=4096, export=True, normal_vjp=True)
    m.setup(fs[0])
    assert m.bound == 0 and not m.active.item()
    for raw, use_normal in [(False, False), (False, True), (True, False)]:
        frames = fs[: 1 if raw else 2]
        ref = [t.cpu().double().requires_grad_() for t in params]
        # The polynomial VJP intentionally bypasses normalization in backward.
        # Use the identity camera to test that convention directly in world space.
        if raw:
            ref[2] = torch.nn.functional.normalize(ref[2].detach()).requires_grad_()
        target = torch.stack(
            [render(cam, camera_params(ref, f.pose), polynomial=raw) for f in frames]
        )
        y = m.forward_cache(frames, params=params, radial=raw, normal=use_normal)
        assert y.data_ptr() == m.image.data_ptr()
        torch.testing.assert_close(y.cpu().double(), target, rtol=0, atol=1e-5)
        channels = [0, 1, 2, 4, 3] + ([6, 7, 8] if use_normal else [])
        # Limit cotangents to supported, well-conditioned depth.
        cot = torch.randn_like(target[..., channels]).float() / (w * h)
        cot[..., 3] *= target[..., 3] > 0.1
        truth = torch.autograd.grad((target[..., channels] * cot).sum(), ref)
        g = cot.contiguous().cuda()
        pose = m.backward_cached(g, tracking_only=False)
        got = [t[:n].clone() for t in m.dx]
        errors = [float((v.cpu() - t).norm() / t.norm()) for v, t in zip(got, truth)]
        print("40 disk, anisotropic K, radial/normal", raw, use_normal, errors)
        assert max(errors) < 1e-5
        expect(RuntimeError, lambda: m.backward_cached(g))
        check = m.external_vjp(
            frames,
            g[..., :3],
            g[..., 3],
            g[..., 4],
            tracking_only=False,
            radial=raw,
            params=params,
            d_normal=g[..., 5:] if use_normal else None,
        )
        delta = max(float((v - t[:n]).abs().max()) for v, t in zip(got, m.dx))
        delta = max(delta, float((pose - check).abs().max()))
        assert delta < 1e-6, delta
        print("cached vs recomputed", delta)
    m.forward_cache(fs[:1], params=params)
    params[0].add_(0.01)
    expect(RuntimeError, lambda: m.backward_cached(g))
    expect(ValueError, lambda: m.forward_cache(fs[:1], params=[p, *params[1:]]))
    expect(ValueError, lambda: m.forward_cache([replace(fs[0], cx=21.0)], params=params))

    # One producer, single-use views and a different tensor address/count per camera.
    gs = torch.randn(8, 1, h, w, 5, device="cuda") / (h * w)

    def inputs(i):
        return [t[: n - i].clone() for t in params]

    def callback(i, image):
        assert image.data_ptr() == m.image.data_ptr()
        return gs[i]

    saved = []
    for i, (twist, dx) in enumerate(m.stream_vjp(fs, callback, params=inputs)):
        assert twist.data_ptr() == m.dpose.data_ptr()
        assert dx[0].data_ptr() == m.dx[0].data_ptr() and len(dx[0]) == n - i
        saved.append([twist.clone(), *[v.clone() for v in dx]])
    assert len(saved) == 8
    for i, (f, result) in enumerate(zip(fs, saved)):
        check = m.external_vjp([f], gs[i], tracking_only=False, params=inputs(i))
        for t, u in zip(result, [check, *m.dx]):
            torch.testing.assert_close(t, u[: len(t)], rtol=0, atol=1.0e-6)
    expect(ValueError, lambda: next(m.stream_vjp(fs + fs[:1], callback)))
    assert not m.active.item() and not m.stats[0].item()
    assert not m.exp.any() and not m.moment.any()
    print("8-view single slot, mutation guards and external pointer isolation OK")

    # Dense pair counts force the exact uncached normal-prefix fallback.
    pair = [fs[0], fs[0]]
    dense = [v.clone() for v in params]
    dense[1].fill_(0.0)
    dense[3].fill_(-3.0)
    grad = torch.randn(2, h, w, 8, device="cuda") / (h * w)
    results = []
    for pairs in [4096, 1920]:
        engine = Mapper(export=True, capacity=64, pairs=pairs, normal_vjp=True)
        engine.setup(pair[0])
        engine.forward_cache(pair, params=dense, normal=True)
        gpose = engine.backward_cached(grad, tracking_only=False)
        assert engine.stats[0].item() == 0
        assert (engine.tile_stats[2].item() > 0) == (pairs == 1920)
        results.append([gpose, *[t[:n].clone() for t in engine.dx]])
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    print("dense prefix replay OK")

    # A and B jointly active. Cleared intervals cannot starve all active tiles.
    m = Mapper(steps=6, capacity=8192, pairs=50000, lambda_n=0.02)
    for i in range(6):
        f = replace(
            fs[i],
            rgb=torch.full_like(fs[i].rgb, 128),
            depth=torch.full_like(fs[i].depth, 1.5),
        )
        m.push(f)
        m.ready.synchronize()
        assert m.check() > 0
        if i == 1:
            count = m.graph_stats[1]
        if i > 1:
            assert m.graph_stats[1] == count
    assert 0 < m.tile_stats[0].item() < m.tile_stats[1].item()
    print("Normal supervision graph and gating OK", m.graph_stats, m.tile_stats.tolist())


if __name__ == "__main__":
    compare()
