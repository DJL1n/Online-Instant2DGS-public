import torch
from tests.regression import frame, h, w, k
from tests.ref_2dgs import render
from online import Mapper

torch.set_num_threads(1)
torch.manual_seed(117)
a = frame(0)
a.depth.fill_(1.5)
a.depth[12, 16] = 0
n = 40
p = 0.038 * torch.randn(n, 3)
p[:, 2] = torch.linspace(1.16, 1.83, n)
q = 0.15 * torch.randn(n, 4)
q[:, 0] = 1
s = 0.09 + torch.rand(n, 2) * 0.05
s[::7] = 0.008
x = [p, s.log(), q, torch.randn(n, 1) - 1.2, torch.rand(n, 3) - 0.5]
xx = [t.double() for t in x]
y0 = render(k, xx)
mask = y0[..., 3] >= 0.5
mask[[0, -1], :] = False
mask[:, [0, -1]] = False
mask[[11, 12, 12, 12, 13], [16, 15, 16, 17, 16]] = False


def loss():
    N = render(k, xx)[..., 6:][mask]
    return (1 + N[:, 2] / N.norm(dim=-1)).sum() / (h * w)


fd = [torch.zeros_like(t) for t in xx]
eps = 2e-7
for t, d in zip(xx, fd):
    for i in range(t.numel()):
        e = t.view(-1)[i]
        v = e.item()
        e.fill_(v + eps)
        hi = loss()
        e.fill_(v - eps)
        lo = loss()
        e.fill_(v)
        d.view(-1)[i] = (hi - lo) / (2 * eps)
m = Mapper(lambda_n=1.0, capacity=128, pairs=4096, export=True)
m.setup(a)
m.bound = n
m.active.fill_(n)
for dst, t in zip(m.x, x):
    dst[:n].copy_(t)
dx = m.gradients([a], [0, 0, 0, 0])
err = [
    ((got.cpu() - ref).norm() / ref.norm()).item() if ref.norm() else got.abs().max().item()
    for ref, got in zip(fd, dx)
]
print(
    "normal FD",
    int(mask.sum()),
    err,
    "normal forward max",
    (m.image[0, :, :, 6:].cpu() - y0[..., 6:]).abs().max().item(),
)
assert max(err) < 1e-5
