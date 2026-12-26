"""Single-owner, single-stream RGB-D mapper. Query/export views alias reusable storage."""

import ctypes as C
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

lib = C.CDLL(str(Path(__file__).parent / "build/libdisc.so"))
ptr = C.c_void_p
lib.execute.restype = C.c_char_p
lib.execute.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr, ptr, ptr]
lib.bestHistory.argtypes = [ptr, C.c_int, C.c_int, C.c_int, C.c_float]
lib.destroy.argtypes = [ptr]
lib.destroy.restype = None
M3_BASE = dict(lambda_depth=1.0, lambda_scale=1.0)
CAUSAL = ONLINE_DEFAULTS = dict(**M3_BASE)


@dataclass(eq=False)
class Frame:
    rgb: torch.Tensor
    depth: torch.Tensor
    pose: np.ndarray
    focal: float


def cameras(frames):
    return None, frames


class View(C.Structure):
    _fields_ = [("pose", C.c_float * 12), ("rgb", ptr), ("depth", ptr)]


def pack(r, t):
    return (C.c_float * 12)(*r.flat, *t)


def view(f, rgb=None, z=None):
    r = f.pose[:3, :3].T
    return View(
        pack(r, -r @ f.pose[:3, 3]),
        rgb.data_ptr() if rgb is not None else None,
        (z if z is not None else f.depth).data_ptr(),
    )


class RGBDSlots:
    def __init__(self, h, w):
        self.slots = []
        for shape, dtype in [((12, 3, h, w), torch.uint8), ((12, h, w), torch.float32)]:
            self.slots.append(
                (
                    torch.empty(shape, dtype=dtype, pin_memory=True),
                    torch.empty(shape, dtype=dtype, device="cuda"),
                )
            )
        self.order = list(range(12))
        self.keys = [None] * 12
        self.events = [torch.cuda.Event() for _ in self.order]

    def stage(self, f, protected):
        if f in self.keys:
            i = self.keys.index(f)
        else:
            i = next(i for i in self.order if self.keys[i] not in protected)
            if self.keys[i] is not None and not self.events[i].query():
                self.events[i].synchronize()
            self.keys[i] = f
            for (cpu, gpu), t in zip(self.slots, (f.rgb, f.depth)):
                cpu[i].copy_(t)
                gpu[i].copy_(cpu[i], non_blocking=True)
            self.events[i].record()
        self.order.remove(i)
        self.order.append(i)
        return view(f, *(gpu[i] for cpu, gpu in self.slots))


class Mapper:
    def __init__(
        self,
        steps=15,
        capacity=250000,
        cache_images=True,
        history=True,
        lambda_depth=1.0,
        lambda_scale=1.0,
        pairs=None,
        square=False,
        export=False,
    ):
        if (
            not 0 < capacity < 2**21
            or steps <= 0
            or (pairs is not None and not 0 < pairs < 2**27)
        ):
            raise ValueError("invalid workspace limits")
        self.handle = ptr()
        self.steps = steps
        self.cap = capacity
        self.pairs = pairs
        self.export = export
        self.square = square
        self.cfg = [1.0, lambda_depth, 0.0, lambda_scale]
        self.serial = 0
        self.frames = deque(maxlen=3)
        self.bank = deque(maxlen=48)
        self.history = history
        self.poses = []
        self.bound = 0

    @property
    def state(self):
        return self

    def __del__(self, destroy=lib.destroy):
        if getattr(self, "handle", None):
            destroy(self.handle)

    def call(self, op, d, f, views=(), data=()):
        result = (C.c_longlong * 3)()
        msg = lib.execute(
            C.byref(self.handle),
            op,
            (ptr * len(data))(*(t.data_ptr() if t is not None else None for t in data)),
            (C.c_int * len(d))(*d),
            (C.c_float * len(f))(*f),
            (View * len(views))(*views),
            result,
            ptr(torch.cuda.current_stream().cuda_stream),
        )
        if msg:
            raise RuntimeError(msg)
        if op >= 0:
            self.graph_stats = list(result)
        return result[0]

    def setup(self, f):
        if self.handle:
            raise RuntimeError("mapper already initialized")
        self.validate(f)
        h, w = f.depth.shape
        self.hw = (h, w)
        self.focal = f.focal
        if min(h, w) < 3 or ((h + 7) // 8) * ((w + 7) // 8) * 2 > 65536:
            raise ValueError("tile range exceeds key width")
        c = self.cap
        self.pairs = self.pairs or (6500000 if w > 800 else 2400000)
        size = self.call(-1, [w, h, c, self.pairs, self.square], [f.focal])

        def buf(*s, dtype=torch.float):
            return torch.empty(*s, dtype=dtype, device="cuda")

        self.x = [buf(c, k) for k in [3, 2, 4, 1, 3]]
        self.dx = [torch.empty_like(t) for t in self.x] if self.export else [None] * 5
        self.image = buf(2, h, w, 9)
        self.moment = buf(13 * c, dtype=torch.int16).zero_()
        self.exp = buf(5 * ((c + 31) // 32) * 8, dtype=torch.int8).zero_()
        self.active = buf(1, dtype=torch.int32).zero_()
        self.stats = buf(5, dtype=torch.int64).zero_()
        self.arena = buf(size, dtype=torch.uint8)
        self.loss_offset = self.call(
            -2,
            [],
            [],
            data=[
                *self.x,
                *self.dx,
                self.image,
                self.moment,
                self.exp,
                self.active,
                self.stats,
                self.arena,
            ],
        )
        self.slots = RGBDSlots(h, w)
        self.report = torch.empty(5, dtype=torch.int64, pin_memory=True).zero_()
        self.ready = torch.cuda.Event()

    def validate(self, f):
        if (
            f.depth.ndim != 2
            or f.rgb.dtype != torch.uint8
            or f.depth.dtype != torch.float32
            or f.rgb.is_cuda
            or f.depth.is_cuda
            or not f.depth.is_contiguous()
            or tuple(f.rgb.shape) != (3, *f.depth.shape)
            or not f.focal > 0
            or f.pose.shape != (4, 4)
            or not np.isfinite(f.pose).all()
        ):
            raise ValueError("invalid RGB-D frame")
        if self.handle and (self.hw != tuple(f.depth.shape) or f.focal != self.focal):
            raise ValueError("fixed intrinsics required")

    def check(self):
        # The benchmark calls this after its frame timing fence.
        if not self.ready.query():
            raise RuntimeError(
                "pending push, wait on mapper.ready before reading statistics"
            )
        if self.report[0]:
            raise OverflowError(
                ("", "pair capacity", "surfel capacity")[int(self.report[0])]
            )
        return int(self.report[4])

    def push(self, f):
        self.validate(f)
        if not self.handle:
            self.setup(f)
        h, w = self.hw
        win = [f, *self.frames]
        current = self.slots.stage(f, win)
        pool = [(u, cpu) for i, u, cpu in self.bank if self.serial - i >= 10]
        if pool:
            arr = (View * (1 + len(pool)))(view(f), *(cpu for _, cpu in pool))
            k = lib.bestHistory(arr, len(pool), w, h, f.focal)
            if k >= 0:
                win[-1] = pool[k][0]
        if self.serial and self.ready.query():
            self.bound = self.check()
        self.bound = min(self.cap, self.bound + (w // 3) * (h // 3))
        views = [current] + [self.slots.stage(u, win) for u in win[1:]]
        self.call(1, [len(win), self.bound, self.serial, self.steps], self.cfg, views)
        self.report.copy_(self.stats, non_blocking=True)
        self.ready.record()
        self.frames.appendleft(f)
        self.poses.append(f.pose.copy())
        if self.history and self.serial % 3 == 0:
            self.bank.append((self.serial, f, view(f)))
        self.serial += 1
        return {"disks": self.active}

    def render(self, f):
        if not self.handle or self.bound <= 0:
            raise RuntimeError("initialize the map first")
        self.validate(f)
        self.call(0, [1, self.bound, -1, 0], [], [view(f)])
        return self.image[0].permute(2, 0, 1)[[0, 1, 2, 4, 3, 5, 6, 7, 8]]

    def gradients(self, frames, config=None, update=False):
        if (
            not self.handle
            or not self.bound
            or not self.export
            or not 1 <= len(frames) <= 2
        ):
            raise ValueError("Mode B requires export=True and B=1/2")
        for f in frames:
            self.validate(f)
        if config is not None and (len(config) != 4 or not np.isfinite(config).all()):
            raise ValueError("four finite loss controls required")
        views = [self.slots.stage(f, frames) for f in frames]
        self.call(
            1 if update else 2,
            [len(frames), self.bound, -1, 1],
            config or self.cfg,
            views,
        )
        return [t[: self.bound] for t in self.dx]

    def correct(self, poses):
        pending = {}
        for i, p in poses.items():
            if (
                not 0 <= i < self.serial
                or p.shape != (4, 4)
                or not np.allclose(p[3], [0, 0, 0, 1])
                or not np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(p[:3, :3]) < 0
            ):
                raise ValueError("invalid SE(3)")
            pending[i] = p @ np.linalg.inv(self.poses[i])
        for i, d in pending.items():
            q = Rotation.from_matrix(d[:3, :3]).as_quat()[[3, 0, 1, 2]]
            self.call(3, [1, self.bound, i, 0], q, [View(pack(d[:3, :3], d[:3, 3]))])
            self.poses[i] = poses[i].copy()

            def new(f):
                return replace(f, pose=self.poses[i])

            # A host view holds the packed pose and a pointer into its paired frame.
            for index, (j, f, _) in enumerate(self.bank):
                if j == i:
                    updated = new(f)
                    self.bank[index] = (j, updated, view(updated))
                    break
            j = self.serial - 1 - i
            if j < len(self.frames):
                self.frames[j] = new(self.frames[j])
