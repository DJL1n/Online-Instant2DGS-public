"""Keep all five original snapshots and original scoring. Also report MAE and 2 cm F1."""

import os
import random
import runpy
import numpy as np
import torch
import torchmetrics
import mapping  # noqa: F401 - initialize upstream modules before evaluation utilities
from utils import evaluation_tool as tool, operations as ops

base = tool.EvaluationTool.eval
mse = tool.cal_mse
ratio = ops.completion_ratio
mae = []
f1 = []
ssim_cpu = tool.cal_ssim
agreement = []


def ssim(pred, gt):
    # Same metric, parameters and test views. Check against original CPU path.
    value = ssim_gpu(pred, gt).item()
    ssim_gpu.reset()
    if len(agreement) < 10:
        diff = abs(value - ssim_cpu(pred, gt))
        agreement.append(diff)
        assert diff < 1e-5, diff
    return value


def depth(pred, gt, mask):
    mae.append((((pred - gt).abs() * mask).sum() / mask.sum().clamp_min(1)).detach())
    return mse(pred, gt, mask)


def mesh(gt, rec, dist_th):
    recall = ratio(gt, rec, dist_th)
    precision = ratio(rec, gt, dist_th)
    f1.append(float(200 * precision * recall / max(1e-10, precision + recall)))
    return recall


def extra(self):
    values = base(self)
    if agreement:
        values["ssim_device_max_error_10"] = max(agreement)
    if mae:
        values["depth_mae_mm"] = (
            1000 * torch.stack(mae).reshape(-1, self.num_map).mean(0)
        ).tolist()
    if f1:
        values["mesh_f1_pct"] = f1
    return values


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    ssim_gpu = torchmetrics.StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
    torch.backends.cudnn.allow_tf32 = False
    tool.cal_ssim = ssim
    ops.completion_ratio = mesh
    tool.EvaluationTool.eval = extra
    tool.cal_mse = depth
    runpy.run_path(os.environ["UP"] + "/eval.py", run_name="__main__")
