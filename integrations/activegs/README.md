# ActiveGS with Online-Instant2DGS v3

Online-Instant2DGS v3 completed a full active exploration mission in Habitat on Replica **office0**. The [ActiveGS planner](https://github.com/dmar-bonn/active-gs/tree/558121a00b2eca84d9851a609e99ebb8e26ea2d8) used predicted depth and confidence from our renderer to choose each next view. The adapter builds its own CUDA library under `build/activegs` and leaves the standard Replica build unchanged.

## Quick start

Use Linux, an RTX 3090 or compatible build target, CUDA 12.4, GNU Make, GNU patch and a separate [ActiveGS environment](https://github.com/dmar-bonn/active-gs/tree/558121a00b2eca84d9851a609e99ebb8e26ea2d8). Follow the upstream installation and dataset terms. ActiveGS uses the Habitat scene, separate from the RGB-D sequences used by the root benchmark.

From the Online-Instant2DGS root, prepare the upstream checkout once. If you already have it, set `ACTIVEGS_ROOT` to its absolute path and activate its environment.

```bash
export ACTIVEGS_ROOT="$PWD/build/active-gs"
git clone https://github.com/dmar-bonn/active-gs.git "$ACTIVEGS_ROOT"
git -C "$ACTIVEGS_ROOT" checkout 558121a00b2eca84d9851a609e99ebb8e26ea2d8
(cd "$ACTIVEGS_ROOT" && bash envs/build.sh)
conda activate active-gs
(cd "$ACTIVEGS_ROOT" && bash data/replica_example.sh)
```

Build and run the v3 mapper from the repository root.

```bash
bash integrations/activegs/build.sh
bash integrations/activegs/run.sh mission v3
```

For the baseline and fixed replay, keep the same output directory. Generate the test poses once if missing. Both maps must use the same test set.

```bash
bash integrations/activegs/run.sh mission native
bash integrations/activegs/run.sh replay
(cd "$ACTIVEGS_ROOT" && { test -s dataset/replica/office0/traj.txt || python data_generation.py scene=replica/office0 use_gui=false; })
for map in native v3 fixed; do
  bash integrations/activegs/run.sh eval "$map"
done
```

Outputs default to `outputs/activegs`. Set `ACTIVEGS_OUT` to a fresh directory to repeat a run. Each mission stores poses and update timings in `runs/<mapper>/frames.jsonl`. Find scores in `experiments/<mapper>/replica/office0/confidence/0/final_result.json`. The two fixed replay entries are the original mapper and v3, in that order. Their time values are cumulative update seconds. Active mission times include simulated travel. The mission clock and generated test poses can vary between runs, so view counts and scores may differ.

## Cross-dataset results

### Eight paired scenes

**Original ActiveGS → ActiveGS with Online-Instant2DGS v3.** Each pair used the same initial pose, confidence planner, 512 × 512 sensor and 1,000 test poses. We ran one mission per mapper per scene on a single RTX 3090 with seed 42. The 300-second mission budget includes mapping, planning and simulated flight. Update timing covers the mapper alone. The planner selected observations independently for each method.

| Scene | ms/update ↓ | Speedup | Updates ↑ | PSNR (dB) ↑ | Depth MAE (mm) ↓ | F1 @ 2 cm (%) ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Replica `office0` | 782.14 → 50.58 | **15.46×** | 176 → 375 | 36.58 → 38.94 | 5.75 → 4.12 | 97.62 → 97.93 |
| Replica `room0` | 824.75 → 56.72 | **14.54×** | 149 → 314 | 29.76 → 26.89 | 11.50 → 9.50 | 94.53 → 94.78 |
| Replica `office3` | 844.68 → 74.15 | **11.39×** | 152 → 314 | 32.67 → 33.64 | 10.06 → 6.57 | 89.89 → 91.78 |
| MP3D `GdvgFV5R1Z5` | 861.01 → 79.37 | **10.85×** | 138 → 296 | 22.59 → 24.65 | 79.92 → 70.80 | 75.06 → 78.41 |
| MP3D `gZ6f7yhEvPG` | 819.11 → 53.00 | **15.45×** | 161 → 342 | 26.13 → 25.89 | 36.36 → 31.77 | 78.19 → 82.76 |
| MP3D `HxpKQynjfin` | 845.26 → 96.43 | **8.77×** | 147 → 286 | 22.86 → 22.35 | 88.35 → 85.14 | 69.23 → 67.02 |
| HM3D `HaxA7YrQdEC` | 897.26 → 89.15 | **10.06×** | 138 → 309 | 21.00 → 20.58 | 212.67 → 241.04 | 36.54 → 38.32 |
| HM3D `BHXhpBwSMLh` | 867.38 → 77.69 | **11.16×** | 150 → 309 | 25.12 → 24.27 | 39.68 → 33.64 | 27.23 → 27.80 |

The mapper processed more views on every scene. Quality varied by trajectory. For example, PSNR dropped on `room0`, mesh F1 fell on `HxpKQynjfin` and depth MAE rose on `HaxA7YrQdEC`. The paired results measure the entire active system.

### All 24 scenes with v3

These are absolute results for v3, including the eight paired scenes above. Only those eight have baseline runs. Each dataset row averages scenes equally. We report the additional Replica scene `office1` separately to preserve the original eight-scene group.

| Dataset | Scenes | ms/update ↓ | Updates | PSNR (dB) ↑ | Depth MAE (mm) ↓ | F1 @ 2 cm (%) ↑ | Explored voxels (%) ↑ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Replica | 8 | 62.21 | 325.4 | 31.09 | 10.15 | 93.87 | 76.85 |
| MP3D | 5 | 68.87 | 308.2 | 21.88 | 113.75 | 65.42 | 68.94 |
| HM3D | 10 | 72.44 | 326.7 | 18.70 | 404.46 | 24.23 | 23.94 |
| Replica · `office1` | 1 | 63.24 | 345.0 | 39.38 | 5.78 | 97.29 | 62.33 |

The [quick-start commands](#quick-start) target `office0`. The expanded evaluation used larger buffers on other scenes. Seven HM3D scenes required a restart with 24-bit disk IDs, capacity for 5.12 million disks and 12 million disk–tile pairs. Limited test-camera coverage on HM3D makes the mesh and exploration metrics important when interpreting image quality.

## Active exploration on Replica office0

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

| Mapper | Mapping (s) ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Depth MAE (mm) ↓ | F1 @ 2 cm (%) ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| Original | 137.21 | 36.46 | 0.9613 | 0.0839 | 5.81 | 97.52 |
| **v3** | **7.85** | **38.72** | **0.9717** | **0.0730** | **4.50** | **98.14** |

Mapping was **17.48× faster** in this single paired run on one RTX 3090. Timings sum synchronized updates, including the first frame, and exclude input transfer, planning, flight and evaluation. The two mappers differ in initialization, sampling, optimization and pruning.

This replay uses the same filtered initialization and normal estimation as the active mission. It replaces an earlier replay with filtering disabled. Both runs used raw depth for the depth loss.

### Short timing test

We separately replayed identical 512 × 512 RGB-D observations and poses three times. With the full eight-view window (updates 8–12), mean update time fell from **732.54 ms to 34.88 ms (21.00×)**. This measures the whole map update, including changes to sampling, optimization and pruning. It excludes navigation and planning.

The reported v3 configuration uses a normal-loss weight of 0.05 and filtered depth for initialization and normal estimation. Depth supervision uses the raw measurements. The two mappers use different optimizer schedules. The v3 replay recorded two FP16 optimizer-state clamps in the second repetition and none in the other two. The full mission did not record this counter.
