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
| Simulated flight time | 74.6 s | 176.7 s |
| Explored volume | 92.04% | 92.52% |
| Peak PyTorch allocation | 5,141 MiB | 2,258 MiB |

See the [main results table](../../README.md) for final reconstruction quality. PSNR and valid-pixel depth MAE use 1,000 test views. Mesh F1 uses a 2 cm threshold. The trajectories and observation counts differ, so this single-scene comparison cannot isolate the effect of the mapper on quality.

## Matched-input replay

We separately replayed identical 512 × 512 RGB-D observations and poses three times. With the full eight-view window (updates 8–12), mean update time fell from **732.54 ms to 34.88 ms (21.00×)**. This measures the whole map update, including changes to sampling, optimization and pruning. It excludes navigation and planning.

The reported v3 configuration uses a normal-loss weight of 0.05 and filtered depth for initialization and normal estimation. Depth supervision uses the raw measurements. The two mappers use different optimizer schedules. The v3 replay recorded two FP16 optimizer-state clamps in the second repetition and none in the other two. The full mission did not record this counter.
