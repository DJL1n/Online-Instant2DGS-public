"""Run the fixed-pose Replica protocol in a fresh process per scene."""

import argparse
import gc
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from online import Frame, Mapper


def similarity(pred, gt):
    axis = torch.arange(-5, 6, dtype=pred.dtype, device=pred.device)
    weights = torch.softmax(-0.5 * (axis / 1.5) ** 2, dim=0)
    win = torch.outer(weights, weights).reshape(1, 1, 11, 11)

    def blur(x):
        return F.conv2d(x.unsqueeze(1), win, padding=5)

    a, b = blur(pred), blur(gt)
    c = (2 * a * b + 1e-4) / (a * a + b * b + 1e-4)
    s = (2 * (blur(pred * gt) - a * b) + 9e-4) / (
        blur(pred.square()) - a * a + blur(gt.square()) - b * b + 9e-4
    )
    return (c * s).mean()


def run(root, scene, output, backend="ours"):
    native = backend != "ours"
    if native:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "integrations/2dgs-slam"))
        from prbonn_adapter import PRBonn, prepare

        scratch = prepare()
        random.seed(42)
        np.random.seed(42)
        output = output / backend
    out = output / scene
    out.mkdir(parents=True, exist_ok=True)
    cam = json.loads((root / "cam_params.json").read_text())["camera"]
    poses = np.loadtxt(root / scene / "traj.txt").reshape(-1, 4, 4)
    assert len(poses) == 2000 and cam["fx"] == cam["fy"]
    assert (cam["cx"], cam["cy"]) == ((cam["w"] - 1) / 2, (cam["h"] - 1) / 2)
    train = list(range(0, 2000, 10))
    test = list(range(5, 2000, 10))
    digest = hashlib.sha256()

    def load(i, record=False):
        folder = root / scene / "results"
        c = cv2.imread(str(folder / f"frame{i:06d}.jpg"))
        z = cv2.imread(str(folder / f"depth{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        if c is None or z is None or z.dtype != np.uint16:
            raise ValueError(f"Invalid frame {i}")
        image = c[:, :, ::-1].transpose(2, 0, 1).copy()
        depth = z.astype(np.float32) / cam["scale"]
        if record:
            for part in (poses[i], image, depth):
                digest.update(np.ascontiguousarray(part))
        return Frame(
            torch.from_numpy(image), torch.from_numpy(depth), poses[i].copy(), cam["fx"]
        )

    def start():
        torch.manual_seed(42)
        if native:
            return PRBonn(scene, backend.split("-")[1], scratch.name)
        return Mapper(capacity=1500000, pairs=6500000)

    def push(model, i, frame):
        if native:
            return model.push(i, frame)
        model.steps = 15 if i else 300
        model.push(frame)
        model.ready.synchronize()
        return model.check()

    @torch.no_grad()
    def render(i, frame):
        return model.render(i, frame) if native else model.render(frame)

    warm = start()
    for i in train[:4]:
        push(warm, i, load(i))
    del warm
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if native:
        torch.cuda.reset_peak_memory_stats()
    model = start()
    records = []
    for i in train:
        frame = load(i, True)
        torch.cuda.synchronize()
        t = time.perf_counter_ns()
        n = push(model, i, frame)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - t) * 1e-6
        free, total = torch.cuda.mem_get_info()
        if native:
            camera = model.backend.key_cameras[i]
            if not torch.equal(camera.gt_pose, camera.T):
                raise RuntimeError(f"Pose changed at mapping frame {i}")
        records.append(
            dict(
                index=i,
                ms=elapsed,
                disks=n,
                graphs=None if native else model.graph_stats,
                driver_mib=(total - free) / 2**20,
            )
        )
    if not native:
        assert int(model.report[3]) == 3285
        assert len({r["graphs"][1] for r in records[1:]}) == 1

    metrics = []
    for i in test:
        frame = load(i, True)
        y = render(i, frame)
        assert torch.isfinite(y).all()
        gt = frame.rgb.cuda().float() / 255
        z = frame.depth.cuda()
        valid = (z > 0.1) & (z < 8)
        covered = valid & (y[4] >= 0.5)
        e = (y[3] - z).abs()
        metrics.append(
            dict(
                index=i,
                psnr=float(-10 * (y[:3] - gt).square().mean().log10()),
                ssim=float(similarity(y[:3], gt)),
                depth_mm=float(e[valid].mean() * 1000),
                covered_mm=float(e[covered].mean() * 1000),
                coverage=float(covered.sum() / valid.sum()),
            )
        )
    stats = {
        k: float(np.mean([r[k] for r in metrics])) for k in metrics[0] if k != "index"
    }
    total_ms = sum(r["ms"] for r in records)
    stats.update(
        total_s=total_ms / 1000,
        ms=total_ms / 200,
        peak_mib=max(r["driver_mib"] for r in records),
        new_graphs=None if native else records[-1]["graphs"][1] - records[1]["graphs"][1],
    )
    # Integrate every finite expected-depth image, without a per-pixel opacity gate.
    tmp = out / "expected.tmp"
    with tmp.open("wb") as fp:
        for i in train:
            z = render(i, load(i))[3].contiguous()
            assert torch.isfinite(z).all()
            z.cpu().numpy().tofile(fp)
    if not native:
        assert int(model.stats[0]) == 0
    tmp.replace(out / "expected.bin")
    payload = dict(
        scene=scene,
        backend=backend,
        seed=42,
        train=train,
        test=test,
        sha256=digest.hexdigest(),
        updates=records,
        metrics=metrics,
        summary=stats,
    )
    (out / "mapping.json").write_text(json.dumps(payload, allow_nan=False))
    print(scene, stats)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("root", type=Path)
    args.add_argument(
        "scene", choices=["room0", "room1", "room2"] + [f"office{i}" for i in range(5)]
    )
    args.add_argument("--out", type=Path, default=Path("outputs"))
    args.add_argument("--backend", choices=["ours", "pr-black", "pr-white"], default="ours")
    opt = args.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    # Native update_map differentiates through its own rasterizer.
    with torch.set_grad_enabled(opt.backend != "ours"):
        run(opt.root, opt.scene, opt.out, opt.backend)
