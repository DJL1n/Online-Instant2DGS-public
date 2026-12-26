"""Convert already-selected PRBonn RGB-D keyframes for Online-Instant2DGS."""

import numpy as np
import torch

from online import Frame


@torch.no_grad()
def to_frame(camera, observation):
    """Take a snapshot of a PRBonn camera and frame without retaining GPU tensors."""
    if camera.uid != observation.camera_id:
        raise ValueError("Camera and observation IDs differ")
    depth = observation.depth
    h, w = camera.image_height, camera.image_width
    if depth.shape != (h, w) or observation.rgb.shape != (3, h, w):
        raise ValueError("Expected H x W depth and 3 x H x W RGB")
    fx = float(camera.fx)
    if not np.allclose(
        [float(camera.fy), float(camera.cx), float(camera.cy)],
        [fx, (w - 1) / 2, (h - 1) / 2], rtol=0, atol=1e-4,
    ):
        raise ValueError("Mapper requires equal focal lengths and a centered principal point")

    # PRBonn stores world-to-camera and normalized RGB. Mapper takes
    # camera-to-world, CPU uint8 RGB and float32 depth in metres.
    pose = np.linalg.inv(camera.T.detach().cpu().double().numpy())
    rgb = observation.rgb.clamp(0, 1).mul(255).round().to("cpu", torch.uint8)
    return Frame(rgb.contiguous(), depth.to("cpu", torch.float32, copy=True).contiguous(),
                 pose, fx)
