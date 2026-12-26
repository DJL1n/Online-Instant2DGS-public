# 2DGS-SLAM mapping on Replica

Use the same RGB-D stream to compare Online-Instant2DGS and the [PRBonn mapper](https://github.com/PRBonn/2DGS-SLAM/tree/4b9c0ceba460a5a8029c330471d34b9f1f570175). Each process maps 200 fixed-pose views and tests 200 interleaved views. No tracker or viewer is required.

## Install the optional baseline

Start in the Online-Instant2DGS repository root with the [build environment and dataset](../../README.md#prepare-replica) ready. Use Linux with CUDA-enabled PyTorch, CUDA toolkit headers, GLM headers, a compatible C++ compiler, Bash, curl, GNU tar and sha256sum.

```bash
make -j3
python -m pip install PyYAML rich einops tqdm Pillow ninja setuptools
bash integrations/2dgs-slam/setup.sh
```

The installer verifies the pinned source archive and builds the rasterizer, simple-knn and fused-ssim under the ignored directory `build/2dgs-slam/`. To use a local copy of the same GitHub tarball, set `PRBONN_ARCHIVE` to its absolute path. The upstream project and its dependencies retain their own licenses. Review their terms before use, including the research-use restrictions on third-party components.

## Run a comparison

Select one GPU before running. Use one process per method and keep other workloads off that GPU when measuring time. Set `REPLICA_ROOT` to the dataset directory. The first command also works without installing PRBonn.

```bash
python replica.py "$REPLICA_ROOT" room0 --backend ours
python replica.py "$REPLICA_ROOT" room0 --backend pr-black
python replica.py "$REPLICA_ROOT" room0 --backend pr-white
```

| Backend | Paper row | Output directory |
|---|---|---|
| `ours` (default) | Ours | `outputs/room0` |
| `pr-black` | PR-Blk, shared black background | `outputs/pr-black/room0` |
| `pr-white` | PR-Wht, native white background | `outputs/pr-white/room0` |

Compare `summary.ms`, `summary.psnr` and `summary.depth_mm` in each `mapping.json`. The three input SHA-256 values should match. For mesh F1, evaluate each directory with the same TSDF and visibility pipeline.

```bash
for dir in outputs/room0 outputs/pr-black/room0 outputs/pr-white/room0; do
  python mesh.py "$REPLICA_ROOT" "$dir"
done
```

The [adapter](prbonn_adapter.py) uses the native gradient mask, Gaussian model, state update, map update and renderer. A temporary copy skips unused GUI, export and pose-graph dependencies. Both engines use four warmup frames before resetting the map, then 300 initialization steps and 15 steps per update. The input poses are fixed. The losses, view selection and storage policy remain specific to each engine. The timing excludes frame decoding, tracking, test rendering and mesh extraction.

## Feed PRBonn keyframes into our mapper

Run the following from the repository root before starting your own mapping script. The conversion helper only requires the Online-Instant2DGS build and a source of matching PRBonn camera and frame objects.

```bash
export PYTHONPATH="$PWD:$PWD/integrations/2dgs-slam${PYTHONPATH:+:$PYTHONPATH}"
```

Here `keyframes` yields pairs of PRBonn `Camera` and `Frame` objects after keyframe selection. The [conversion helper](keyframes.py) snapshots the input tensors, converts RGB to bytes and inverts the camera pose. Depth must be in metres. This interface consumes poses directly and does not run tracking.

```python
from keyframes import to_frame
from online import Mapper

mapper = Mapper(capacity=1_500_000, pairs=6_500_000)
for index, (camera, observation) in enumerate(keyframes):
    frame = to_frame(camera, observation)
    mapper.steps = 300 if index == 0 else 15
    mapper.push(frame)
    mapper.ready.synchronize()
    mapper.check()
    depth = mapper.render(frame)[3].clone()
```

Use a fixed resolution, equal focal lengths and a centered principal point. This example converts live tensors to CPU arrays. Its transfer and rendering costs are outside the fixed-pose benchmark above.
