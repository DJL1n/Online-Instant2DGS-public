import numpy as np
import torch
from scipy.spatial.transform import Rotation
from online import Mapper
from tests.regression import frame, k, h, w
from tests.online_edges import camera_params
from tests.ref_2dgs import render

torch.manual_seed(117)
fs = [frame(1), frame(-2)]
m = Mapper(capacity=128, pairs=4096, export=True)
m.setup(fs[0])
n = 40
m.bound = n
m.active.fill_(n)
p = 0.038 * torch.randn(n, 3)
p[:, 2] = torch.linspace(1.16, 1.83, n)
q = 0.12 * torch.randn(n, 4)
q[:, 0] = 1
s = 0.09 + torch.rand(n, 2) * 0.05
s[::7] = 0.008
x = [p, s.log(), q, torch.randn(n, 1) - 1.2, torch.rand(n, 3) - 0.5]
for dst, t in zip(m.x, x):
    dst[:n].copy_(t)
xx = [t.double() for t in x]
eps = 2e-7
allvals = []
cots = []
masked = []
for f in fs:

    def image(d):
        E = np.eye(4)
        E[:3, :3] = Rotation.from_rotvec(d[3:]).as_matrix()
        E[:3, 3] = d[:3]
        return render(k, camera_params(xx, f.pose @ np.linalg.inv(E)), True)

    y, v, l = image(np.zeros(6))
    stable = torch.ones((h, w), dtype=torch.bool)
    targets = [f.rgb.permute(1, 2, 0).double() / 255.0, f.depth.double()]

    def losses(z):
        rgb = (z[..., :3] - targets[0]).abs().mean(-1)
        depth = (z[..., 4] - targets[1]).abs() * (y[..., 3] >= 0.5)
        return torch.stack([rgb, depth, rgb + 0.8 * depth + 0.2 * (z[..., 3] - 0.72).square()])

    diff = []
    for d in np.eye(6) * eps:
        a, av, al = image(d)
        b, bv, bl = image(-d)
        stable &= ~((av != bv) | ((al != bl) & av)).any(0)
        stable &= ((a[..., :3] - targets[0]) * (b[..., :3] - targets[0]) >= 0).all(-1)
        stable &= (a[..., 4] - targets[1]) * (b[..., 4] - targets[1]) >= 0
        diff.append((losses(a) - losses(b)) / (2 * eps))
    print(
        "max contributors",
        v.sum(0).max().item(),
        "lowpass",
        (v & l & stable).sum().item(),
        "masked",
        (~stable).sum().item(),
    )
    assert v.sum(0).max() > 32 and (v & l & stable).any()
    allvals.append((torch.stack(diff, -1) * stable[..., None]).mean((1, 2)))
    z = y.clone().requires_grad_()
    cots.append(
        torch.stack(
            [
                torch.autograd.grad((val * stable).mean(), z, retain_graph=True)[0]
                for val in losses(z)
            ]
        )
    )
ref = torch.stack(allvals, 1)
cots = torch.stack(cots, 1).float().cuda()
results = {}
for name, truth, go in zip(["photo", "depth", "mix"], ref, cots):
    args = (fs, go[..., :3], go[..., 4], go[..., 3])
    dx = [torch.rand_like(t) for t in m.dx]
    for a, b in zip(m.dx, dx):
        a.copy_(b)
    pose = m.external_vjp(*args)
    assert (
        all(torch.equal(a, b) for a, b in zip(m.dx, dx)) and not m.moment.any() and not m.exp.any()
    )
    assert all(torch.equal(a[:n].cpu(), b) for a, b in zip(m.x, x))
    joint = m.external_vjp(*args, tracking_only=False)
    assert torch.allclose(joint, pose, atol=1e-6, rtol=1e-5)
    err = (pose.cpu() - truth).norm(dim=-1) / truth.norm(dim=-1)
    print(name, err.tolist())
    results[name] = err.tolist()
    assert max(err) < 1e-5
assert not m.stats[0].item()
