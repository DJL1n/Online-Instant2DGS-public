# ActiveGS · v3 results preview

Online-Instant2DGS v3 completed a full active exploration mission in Habitat on Replica **office0**. The [ActiveGS planner](https://github.com/dmar-bonn/active-gs/tree/558121a00b2eca84d9851a609e99ebb8e26ea2d8) used predicted depth and confidence from our renderer to choose each next view. This page reports experimental results. The adapter is not included in the v2.0 software archive or available for download yet.

## Active exploration

We ran each mapper once on the same RTX 3090 with seed 42 and a 300-second mission budget. Both used the same simulator, voxel map, candidate generator and confidence-based planner. The budget counts mapping, planning and simulated flight. Wall time includes checkpoints and excludes simulator startup and offline evaluation.

| Metric | Original ActiveGS | ActiveGS with v3 |
|:--|--:|--:|
| Mapping time per update | 782.14 ms | 50.58 ms |
| Rendering time per candidate | 2.214 ms | 0.522 ms |
| Total mapping time | 137.66 s | 18.97 s |
| Mission wall time | 303.03 s | 292.03 s |
| Mapped views | 176 | 375 |
| Path length | 74.63 m | 176.68 m |
| Simulated flight time | 74.6 s | 176.7 s |
| Explored volume | 92.04% | 92.52% |
| Peak PyTorch allocation | 5,141 MiB | 2,258 MiB |

See the [main results table](../../README.md) for final reconstruction quality. PSNR and valid-pixel depth MAE use 1,000 test views. Mesh F1 uses a 2 cm threshold. The trajectories and observation counts differ, so this single-scene comparison cannot isolate the effect of the mapper on quality.

![Views, distance and reconstruction quality over mission time](../../assets/activegs_office0.svg)

Each point marks the first completed update after a 60-second budget threshold. At **120.25 s**, v3 had travelled **75.30 m**, slightly farther than the original mapper at **300.90 s** (74.63 m). At those two checkpoints, PSNR was 38.35 vs. 36.58 dB, depth MAE was 4.97 vs. 5.75 mm and mesh F1 was 97.51% vs. 97.62%. Distance measures travel along the path. Explored volume increased by only 0.48 percentage points at the final checkpoint.

## Matched-input replay

We regenerated 176 RGB-D observations at the original ActiveGS poses in Habitat and cached them once, including depth noise. Each mapper received the same frames in the same order. We evaluated both final maps on the same 1,000 test views and used the same mesh evaluation as above.

On one RTX 3090, synchronized map updates including the first frame took **138.50 s vs. 8.49 s (16.32×)** in total, excluding input transfer, planning, flight and evaluation. In this single replay, v3 gained 0.11 dB PSNR and 0.63 percentage points of mesh F1. SSIM was nearly unchanged. LPIPS worsened from 0.0839 to 0.0973 and depth MAE increased from 5.82 to 8.06 mm. The gain in depth accuracy during active exploration did not carry over to fixed inputs.

### Short timing test

We separately replayed identical 512 × 512 RGB-D observations and poses three times. With the full eight-view window (updates 8–12), mean update time fell from **732.54 ms to 34.88 ms (21.00×)**. This measures the whole map update, including changes to sampling, optimization and pruning. It excludes navigation and planning.

The reported v3 configuration uses a normal-loss weight of 0.05 and filtered depth for initialization and normal estimation. Depth supervision uses the raw measurements. The two mappers use different optimizer schedules. The v3 replay recorded two FP16 optimizer-state clamps in the second repetition and none in the other two. The full mission did not record this counter.
