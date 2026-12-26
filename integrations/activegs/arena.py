"""ActiveGS-specific persistent Core v3 backend, single Habitat camera, no autograd."""

import os
import numpy as np
import torch
from mapping.gaussian_map import GaussianMap
import online as v3

C0 = 0.28209479177387814


class Query:
    def __init__(
        self, extrinsics, intrinsics, gaussians_attr, background, near_far, resolution, device
    ):
        self.m = gaussians_attr
        self.poses = extrinsics.contiguous()
        self.h, self.w = map(int, resolution)
        assert self.poses.dtype == torch.float32
        assert self.h <= self.m.h and self.w <= self.m.w
        fx, fy, cx, cy = self.m.intr
        sx = self.w / self.m.w
        sy = self.h / self.m.h
        self.k = [sx * fx, sy * fy, sx * (cx + 0.5) - 0.5, sy * (cy + 0.5) - 0.5]

    def render_view(self, i):
        a = self.m
        m = a.core
        m.call(13, [a.n, self.w, self.h], self.k, [a.views[-1]], data=[self.poses[i], a.conf])
        # The planner mutates its confidence image before it requests the next candidate.
        npix = self.h * self.w
        y = m.image.view(-1)
        f = y[: 9 * npix].view(self.h, self.w, 9).permute(2, 0, 1)
        return (
            f[:3],
            f[4:5],
            f[6:9],
            f[3:4],
            None,
            y[9 * npix : 10 * npix].view(1, self.h, self.w),
            None,
            None,
            None,
        )


class ArenaMap(GaussianMap):
    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.core = v3.Mapper(
            steps=10,
            capacity=1600000,
            pairs=3000000,
            lambda_n=float(os.environ.get("NORMAL", ".05")),
        )
        self.smooth = os.getenv("SMOOTH", "1") == "1"
        self.views = []
        self.history = []
        self.weights = []
        self.n = 0
        self.events = None
        self.nv = 0
        self.scale_factor = 1.0
        self.cfg4 = [
            1.0,
            0.8,
            0.0,
            float(os.environ.get("SCALE", "0.1")),
            float(os.environ.get("RATE", "1")),
            float(os.environ.get("GEOM", "1")),
        ]

    def initialize(self, rgb, K):
        m = self.core
        self.h, self.w = h, w = rgb.shape[-2:]
        self.intr = (K[0, 0] * w, K[1, 1] * h, K[0, 2] * w - 0.5, K[1, 2] * h - 0.5)
        m.setup(
            v3.Frame(
                torch.empty(3, h, w, dtype=torch.uint8), torch.empty(h, w), np.eye(4), *self.intr
            )
        )
        self.visible = torch.empty(m.cap, dtype=torch.int32, device=self.device)
        self.aux = torch.zeros(m.cap, 5, device=self.device)
        self.err = torch.zeros(8, device=self.device)
        self.host_err = torch.empty(8, pin_memory=True)
        self.seed_cap = (h // 3) * (w // 3)
        assert self.optimization_steps == 10 and self.cfg.sampler.batch_size == 8

    @staticmethod
    def smooth_seed(z):
        # The inverse depth of a plane is affine. Retain the raw sample near
        # holes or discontinuities. Never replace the measured training target.
        inv = z.clamp_min(0.1).reciprocal()
        planes = torch.stack((inv, inv.square(), (z > 0.1).float()))
        u, q, valid = torch.nn.functional.avg_pool2d(planes, 9, 1, 4, count_include_pad=False)
        keep = (
            (valid > 0.999) & (q - u.square() < 0.0009 * u.square()) & ((inv - u).abs() < 0.035 * u)
        )
        return torch.where(keep, u.reciprocal(), z).contiguous()

    def stage(self, f):
        rgb = f["rgb"]
        z = f["depth"].view(rgb.shape[-2:]).contiguous()
        if not self.views:
            self.initialize(rgb, f["intrinsic"].cpu().numpy())
        c2w = f["extrinsic"].cpu().numpy()
        rot = c2w[:3, :3].T
        color = (rgb * 255).round().clamp_(0, 255).to(torch.uint8).contiguous()
        normal = torch.empty((*z.shape, 3), device=self.device, dtype=torch.float16)
        self.seed_z = self.smooth_seed(z) if self.smooth else z
        if v3.lib.observe(
            self.seed_z.data_ptr(),
            normal.data_ptr(),
            self.w,
            self.h,
            *self.intr,
            torch.cuda.current_stream().cuda_stream,
        ):
            raise RuntimeError("sensor normals failed")
        self.history.append((color, z, normal))
        self.views.append(
            v3.View(
                v3.pack(rot, -rot @ c2w[:3, 3]), color.data_ptr(), z.data_ptr(), normal.data_ptr()
            )
        )
        self.birth_view = v3.View(
            self.views[-1].pose, color.data_ptr(), self.seed_z.data_ptr(), normal.data_ptr()
        )
        self.weights.append(10.0)
        self.origin = f["extrinsic"][:3, 3]

    def schedule(self):
        # Snapshot error weights at the frame boundary instead of syncing every round.
        n = len(self.views)
        self.nv = min(n, 8)
        latest = list(range(max(0, n - 3), n))
        hist = max(0, n - 3)
        draws = [[]] * 10
        if hist:
            p = np.maximum(self.weights[:hist], 1e-7)
            p /= p.sum()
            draws = [
                np.random.choice(hist, min(hist, 5), p=p, replace=False).tolist() for _ in range(10)
            ]
        ids = [latest + draw for draw in draws]
        return ids[-1], [self.views[i] for batch in ids for i in batch]

    def prune_rows(self):
        m = self.core
        n = self.n
        ids = torch.where((self.aux[:n, 0] > 0) & (m.x[3][:n, 0] > -2.19722458))[0]
        left = ids.numel()
        if left == 0:
            raise RuntimeError("empty map after visibility check")
        if left == n:
            return
        # Gather both FP16 moments of each field along with its surfel.
        offset = 0

        def gather(buf):
            buf[:left].copy_(buf.index_select(0, ids))
            buf[left:n].zero_()

        for x in m.x:
            gather(x)
            end = offset + 2 * x.numel()
            gather(m.moment[offset:end].view(m.cap, -1))
            offset = end
        gather(m.exp[: m.cap])
        gather(self.aux)
        self.n = left
        m.active.fill_(left)
        m.stats[4].fill_(left)

    def attrs(self):
        n = self.n
        m = self.core
        self._means = m.x[0][:n]
        self._rotations = m.x[2][:n]
        self._opacities = m.x[3][:n, 0]
        self.view_supports = self.aux[:n, 0]
        self.view_scores = self.aux[:n, 1]
        self.view_means = self.aux[:n, 2:5]

    def post(self):
        m = self.core
        # One front-facing, valid-depth visibility pass after all ten rounds.
        m.call(12, [self.bound], [], [self.views[-1]], data=[self.visible])
        self.host_err.copy_(self.err, non_blocking=True)
        m.report.copy_(m.stats, non_blocking=True)
        m.ready.record()
        m.ready.synchronize()
        self.n = m.check()
        self.attrs()
        hit = self.visible[: self.n].float()
        v = self.origin - self._means
        dist = v.norm(dim=1).clamp_min_(1e-7)
        v.div_(dist[:, None])
        self.view_supports.add_(hit)
        self.view_means.add_(
            (v - self.view_means) * (hit / self.view_supports.clamp_min(1))[:, None]
        )
        cosine = (self.get_normals * v).sum(1).clamp_(0, 1)
        self.view_scores.add_(hit * cosine * (1 - dist / 5).clamp_(0, 1))
        if len(self.views) % self.prune_interval == 0:
            self.prune_rows()
            self.attrs()
        self.conf = super().get_confidences
        self.is_init = True

    @property
    def get_confidences(self):
        return self.conf

    def get_attr(self):
        return self

    def save(self, save_path, index="final"):
        # Convert only when serializing an upstream checkpoint for official evaluation.
        self._harmonics = (self.core.x[4][: self.n] * C0 + 0.5).unsqueeze(1)
        self._scales = torch.nn.functional.pad(self.core.x[1][: self.n], (0, 1), value=-1e10)
        super().save(save_path, index)
        self._harmonics = self._scales = None

    def mark(self):
        if self.events is not None:
            self.events[len(self.labels)].record()
            self.labels.append(1)

    @torch.no_grad()
    def update(self, dataframe):
        self.labels = []
        self.mark()
        self.stage(dataframe)
        m = self.core
        self.bound = min(m.cap, self.n + self.seed_cap)
        self.mark()
        m.call(10, [self.bound, len(self.views) - 1], [], [self.birth_view])
        self.mark()
        ids, packet = self.schedule()
        self.err.zero_()
        self.mark()
        if getattr(self, "trace", False):
            torch.cuda.nvtx.range_push("train")
        m.call(11, [self.bound, self.nv, 10], self.cfg4, packet, [self.err])
        if getattr(self, "trace", False):
            torch.cuda.nvtx.range_pop()
        self.mark()
        self.post()
        for j, k in enumerate(ids):
            self.weights[k] = max(1.0e-7, float(self.host_err[j]) / (self.h * self.w))
        self.mark()

    def status(self):
        return dict(
            graph=self.core.graph_stats,
            views=self.nv,
            pairs=int(self.core.report[1]),
            batches=int(self.core.report[3]),
        )

    @property
    def get_harmonics(self):
        return (self.core.x[4][: self.n] * C0 + 0.5).unsqueeze(1)

    @property
    def get_scales(self):
        return torch.nn.functional.pad(self.core.x[1][: self.n].exp().clamp_max_(0.05), (0, 1))
