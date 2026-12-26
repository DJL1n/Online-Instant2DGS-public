"""Fixed-pose Replica bridge to PRBonn's native mapping updates."""

import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "build" / "2dgs-slam"


def prepare():
    """Drop GUI, export and pose-graph dependencies in a process-local copy."""
    if not (ROOT / "configs/replica").is_dir():
        raise RuntimeError("Run bash integrations/2dgs-slam/setup.sh first")
    tmp = TemporaryDirectory()
    dest = Path(tmp.name)
    for package in ("utils", "gaussian_splatting"):
        shutil.copytree(ROOT / package, dest / package)
    for name in ("utils/slam_frontend.py", "utils/slam_backend.py",
                 "gaussian_splatting/scene/gaussian_model.py"):
        file = dest / name
        source = file.read_text()
        if name.endswith("slam_frontend.py"):
            start = source.index("from utils.eval_utils import")
            stop = source.index("# Minimum linear scale", start)
            source = source[:start] + source[stop:]
        skip = ("import open3d ", "from plyfile ", "from utils.pgo ",
                "self.pgo = PoseGraphManager(")
        file.write_text("".join(line for line in source.splitlines(True)
                                if not line.lstrip().startswith(skip)))
    extensions = ("diff-surfel-rasterization", "simple-knn", "fused-ssim")
    sys.path[:0] = [str(dest), str(dest / "gaussian_splatting")] + [
        str(ROOT / "submodules" / module) for module in extensions
    ]
    return tmp


class PRBonn:
    def __init__(self, scene, background, scratch):
        from utils.config_utils import load_config
        from utils.slam_frontend import FrontEnd, Camera, Frame
        from utils.slam_backend import BackEnd, GaussianModel, render

        # The pinned config loader resolves inherited YAML relative to cwd.
        cwd = Path.cwd()
        try:
            os.chdir(ROOT)
            cfg = load_config(f"configs/replica/{scene}.yaml")
        finally:
            os.chdir(cwd)
        training = cfg["Training"]
        training["enable_loop_closure"] = False
        if background == "black":
            training["background_color"] = "black"
        if training["background_color"] != background or cfg["Results"]["map_refine"]:
            raise ValueError("Unexpected Replica background or refinement settings")
        cfg["Results"]["save_dir"] = str(scratch)
        self.front = FrontEnd(cfg)
        self.front.edge_threshold = training["edge_threshold"]
        self.front.rgb_boundary_threshold = training["rgb_boundary_threshold"]
        self.backend = BackEnd(cfg)
        self.backend.set_params()
        if (self.backend.init_iter_num, self.backend.key_frame_iter_num) != (300, 15):
            raise ValueError("Expected 300 initialization and 15 incremental steps")
        params = cfg["model_params"]
        self.model = GaussianModel(params["sh_degree"], params["initial_opacity"])
        self.model.training_setup(SimpleNamespace(**cfg["opt_params"]))
        self.backend.gaussians = self.model
        self.Camera, self.Frame, self.draw = Camera, Frame, render

    def camera(self, index, frame):
        h, w = frame.depth.shape
        k = torch.tensor([[frame.focal, 0., (w - 1) / 2],
                          [0., frame.focal, (h - 1) / 2], [0., 0., 1.]])
        w2c = torch.as_tensor(np.linalg.inv(frame.pose), dtype=torch.float32, device="cuda")
        return self.Camera(index, w2c, w2c.clone(), k, h, w)

    def push(self, index, frame):
        be = self.backend
        cam = self.camera(index, frame)
        rgb = frame.rgb.cuda().float() / 255
        z = frame.depth.cuda()
        _, mask = self.front.compute_grad_mask(rgb)
        valid = mask & (z > be.min_depth) & (z < be.max_depth)
        obs = self.Frame(index, rgb, z, mask, valid)
        be.key_frames[index], be.key_cameras[index] = obs, cam
        be.cam_id_list.append(index)
        be.cam_sliding_window.append(index)
        self.model.optimizer.zero_grad(set_to_none=True)
        if index:
            be.update_state(cam)
        be.update_map(cam, obs, be.key_frame_iter_num if index else be.init_iter_num)
        return len(self.model.get_xyz)

    def render(self, index, frame):
        p = self.draw(self.camera(index, frame), pc=self.model,
                      bg_color=self.backend.bg_color, render_option="all")
        return torch.cat((p["render"].clamp(0, 1), p["rend_depth_expected"],
                          p["rend_alpha"]), dim=0)
