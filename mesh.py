"""Replica TSDF and NICE-SLAM view-frustum evaluation for replica.py outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
from scipy.spatial import cKDTree


def reconstruct(out, c, poses, indices):
    api = o3d.pipelines.integration
    field = api.ScalableTSDFVolume(5 / 512, 0.04, api.TSDFVolumeColorType.NoColor)
    h, w = c["h"], c["w"]
    calibration = o3d.camera.PinholeCameraIntrinsic(
        w, h, c["fx"], c["fy"], c["cx"], c["cy"]
    )
    zfile = out / "expected.bin"
    assert zfile.stat().st_size == 4 * len(indices) * h * w
    stack = np.memmap(zfile, dtype="float32", mode="r", shape=(len(indices), h, w))
    dummy = o3d.geometry.Image(np.zeros((h, w, 3), dtype=np.uint8))
    for idx, z in zip(indices, stack):
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            dummy,
            o3d.geometry.Image(z.copy()),
            depth_scale=1.0,
            depth_trunc=30.0,
            convert_rgb_to_intensity=False,
        )
        field.integrate(rgbd, calibration, np.linalg.inv(poses[idx]))
    m = field.extract_triangle_mesh()
    return trimesh.Trimesh(
        np.asarray(m.vertices), np.asarray(m.triangles), process=False
    )


def clip(m, c, poses):
    # Frustum union only. Keep a triangle if at least one vertex is seen.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xyz = torch.tensor(np.asarray(m.vertices), device=device, dtype=torch.float32)
    points = torch.nn.functional.pad(xyz, (0, 1), value=1.0)
    intrinsic = points.new_tensor(
        [[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]]
    )
    view = poses.astype("float32")
    view[:, :3, 1:3] *= -1
    matrices = torch.as_tensor(np.linalg.inv(view), device=device)
    hit = torch.zeros(len(points), device=device, dtype=torch.bool)
    remaining = torch.arange(len(hit), device=device)
    for block in matrices.split(20):
        subset = points[remaining]
        for transform in block:
            local = subset @ transform[:3].T
            local[:, 0] *= -1
            x, y, z = (local @ intrinsic.T).unbind(1)
            z = z + 1e-5
            u, v = x / z, y / z
            hit[remaining] |= (z <= 0) & (u > 0) & (u < c["w"]) & (v > 0) & (v < c["h"])
        remaining = remaining[~hit[remaining]]
        if not remaining.numel():
            break
    count = len(m.faces)
    m.update_faces(hit.cpu().numpy()[m.faces].any(axis=1))
    m.remove_unreferenced_vertices()
    assert m.area > 0
    return [count, len(m.faces)]


def compare(pred, gt):
    def vertices(m):
        return o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(np.asarray(m.vertices))
        )

    reg = o3d.pipelines.registration
    result = reg.registration_icp(
        vertices(pred),
        vertices(gt),
        0.10,
        np.eye(4),
        reg.TransformationEstimationPointToPoint(),
    )
    transform = result.transformation
    a, b = [
        trimesh.sample.sample_surface(mesh, 200000, seed=seed)[0]
        for mesh, seed in ((pred, 42), (gt, 43))
    ]

    def score(p):
        d1 = cKDTree(b).query(p, workers=2)[0]
        d2 = cKDTree(p).query(b, workers=2)[0]
        precision, recall = 100 * np.mean(d1 < 0.05), 100 * np.mean(d2 < 0.05)
        return dict(
            precision=precision,
            cr=recall,
            f1=2 * precision * recall / max(1e-12, precision + recall),
            acc_cm=100 * d1.mean(),
            comp_cm=100 * d2.mean(),
        )

    return dict(
        raw=score(a),
        aligned=score(a @ transform[:3, :3].T + transform[:3, 3]),
        icp=transform.tolist(),
        fitness=result.fitness,
    )


def run(root, out):
    m = json.loads((out / "mapping.json").read_text())
    scene = m["scene"]
    cam = json.loads((root / "cam_params.json").read_text())["camera"]
    poses = np.loadtxt(root / scene / "traj.txt").reshape(2000, 4, 4)
    assert m["train"] == list(range(0, 2000, 10))
    pred = reconstruct(out, cam, poses, m["train"])
    gt = trimesh.load(root / f"{scene}_mesh.ply", process=False)
    faces = dict(gt=clip(gt, cam, poses), pred=clip(pred, cam, poses))
    data = compare(pred, gt)
    data.update(
        faces=faces,
        n_poses=2000,
        samples=200000,
        voxel_m=5 / 512,
        trunc_m=0.04,
        depth_trunc_m=30.0,
    )
    (out / "visible.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print(scene, data["aligned"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.root, args.output)
