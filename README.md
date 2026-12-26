# Online-Instant2DGS: Persistent-Graph Online 2D Gaussian Splatting with Fused Geometric Supervision

<p align="center">
  <b>Junlin Dai</b><br>
  University of Chinese Academy of Sciences (UCAS)<br><br>
  <a href="https://doi.org/10.5281/zenodo.25645829"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25645829.svg" alt="Zenodo DOI for v1.0-preprint"></a>
  <a href="paper/Online-Instant2DGS-v1.pdf"><img src="https://img.shields.io/badge/Preprint-PDF%20(v1)-b31b1b.svg" alt="Preprint PDF"></a>
  <a href="#benchmark-results"><img src="https://img.shields.io/badge/Benchmark-Replica%208--Scene-2e7d32.svg" alt="Benchmark"></a>
  <a href="#acknowledgments-and-lineage"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

> **Release Note (Dec 2026):** This repository hosts the **v1 Preprint PDF** and verified **benchmark results** for *Online-Instant2DGS*. We plan to submit to arXiv when registration reopens on Dec 28, 2026. A clean-room open-source CUDA backend built directly atop InstantGS is being prepared for the next release.

---

## Overview

Inspired by sub-second graph-captured splatting engines such as **InstantGS**, **Online-Instant2DGS** brings persistent CUDA Graph execution and quantized optimization to **online 2D Gaussian Splatting (2DGS)** for low-latency explicit surface reconstruction.

Directly streaming an offline pure-photometric fast-path 2DGS engine exposes three structural challenges:

1. **Streaming Geometric Collapse:** Online 2DGS uses zero-thickness surfels without a post-hoc offline refinement stage. On a 43-keyframe TUM `fr1/desk` diagnostic stream, mean covered depth MAE worsens from **52.33 mm** at 15 steps/keyframe to **109.82 mm** at 210 steps/keyframe under pure photometric optimization. In separate single runs, the 95th percentile of the major semi-axis grows 3.5×. We observe grazing angles and near-camera predictions that can block alpha-gated seeding.
2. **Cross-Frame Graph Thrashing:** Per-frame workspace teardown combined with intra-frame sorting topology switches (18-node vs. 16-node graphs) triggers repeated `cudaGraphInstantiate` rebuilds (222 builds across 111 pushes).
3. **In-Place Pose Update Disruptions:** A global reset after external SE(3) corrections discards quantized optimizer states and compiled graphs.

**Online-Instant2DGS** addresses these bottlenecks through:

- **Persistent Multi-Topology CUDA Graphs & Slot-Based Streaming I/O (T1 + T2):** Zero graph rebuilds after frame 2 across the eight Replica runs, pinned fixed-address RGB-D window/history slots, and GPU CUB seed lifting (`2.113 -> 0.062 ms` P50 on `Desk-111`).
- **Single-Pass Fused Geometric Supervision (M2):** Analytical observed-depth L1/Huber gradients and an in-place soft major-axis scale penalty fused directly into the quantized Adam CUDA backward pass (`0 B` extra persistent per-surfel state, verified against FP64 central differences and multi-bucket PyTorch gradients).
- **Budget-Agnostic Piecewise Geometric LR & In-Place SE(3) Retention:** Stabilizes long-budget depth (`36.27 -> 35.01 mm` from 15 to 210 steps on `Desk-43`) while preserving short-budget appearance and retaining quantized optimizer states and compiled graphs (`0` rebuilds) across the tested SE(3) pose updates.

<p align="center">
  <img src="assets/fig2_architecture.png" width="76%" alt="Online-Instant2DGS Architecture">
</p>

---

## Release Status

- [x] **Preprint v1 PDF** (`paper/Online-Instant2DGS-v1.pdf`)
- [x] **Verified Replica 8-Scene & Diagnostic Benchmark Summaries** (`benchmarks/`)
- [ ] **arXiv v1 Identifier** (to be linked when assigned)
- [ ] **Clean-Room Open-Source CUDA Backend & Reproducibility Scripts** (in progress)

---

## Benchmark Results

### 1. Replica 8-Scene Fixed-GT Keyframe Benchmark (Single RTX 3090)

Evaluated on all 8 Replica scenes (`1200×680`, 200 mapping / 200 interleaved test views, 300 init + 15 steps/keyframe, NICE-SLAM frustum culling across all 2,000 poses, 10 cm ICP, 5 cm F1). Memory reports the maximum end-of-frame driver-reported usage (MiB).

Depth L1 uses only the ground-truth mask `0.1 < Z < 8 m`. For TSDF fusion, both methods export expected depth (zero-based channel 3) after a finiteness check, with no opacity, predicted-range or ground-truth mask before Open3D (depth scale 1, depth truncation 30 m, voxel size 5/512 m, TSDF truncation 4 cm). Synchronous mapping includes initialization and excludes tracking, decoding, evaluation and meshing. Views per step and cache policies differ.

| Method (8-Scene Mean) | PSNR (dB) ↑ | SSIM ↑ | Depth L1 (mm) ↓ | Acc / Comp (cm) ↓ | Culled F1 (%) ↑ | Map Time (s) ↓ | ms / Frame ↓ | Mem (MiB) ↓ | Graph Rebuilds (after f2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PRBonn 2DGS-SLAM (Black BG) | 29.05 | 0.8956 | 7.95 | 1.394 / 3.037 | 93.59 | 85.33 | 426.67 | 5,229 | — |
| PRBonn 2DGS-SLAM (Native White BG) | 27.88 | 0.8923 | 8.13 | — | 93.57 | 83.16 | 415.80 | 5,206 | — |
| **Online-Instant2DGS (Ours)** | **35.76** | **0.9583** | **3.19** | **1.323 / 3.012** | **93.81** | **7.79** | **38.94** | **1,763** | **0** |

- **10.96×** faster synchronous mapping than PRBonn 2DGS-SLAM under unified black background (**10.68×** vs. native white background), **66.3%** lower driver memory, **+6.71 dB** PSNR, and **59.8%** lower expected-depth L1 across all 8 scenes.
- **Offline Pure-Photometric Reference (`Instant2DGS`, 999 updates, no post-hoc refine):** On the same 200 frames of `room0` / `office0`, offline pure-photometric training reaches high PSNR (`37.19 / 43.08 dB`) but yields `91.31 / 31.81 mm` depth L1 and `53.76% / 75.15%` culled Mesh F1 (vs. our `4.45 / 1.94 mm` and `93.63% / 96.86%`).
- Full per-scene numbers are provided in [`benchmarks/replica_8scene_summary.csv`](benchmarks/replica_8scene_summary.csv).

### 2. Multi-Budget Geometric Stability (`Desk-43`, 3-Run Mean)

PRBonn selects 43 mapping keyframes from the first 100 stride-two samples of TUM `fr1/desk`. The remaining 57 are test views. After 300 initialization steps, the per-keyframe budget varies below. Both desk protocols measure covered MAE where `0 < Z < 8 m` and `alpha >= 0.5`.

<p align="center">
  <img src="assets/fig1_stability.png" width="66%" alt="Streaming Geometric Collapse vs. Online-Instant2DGS">
</p>

| Strategy (PSNR dB / Covered MAE mm) | 15 Steps | 60 Steps | 120 Steps | 210 Steps |
| :--- | :---: | :---: | :---: | :---: |
| Pure Photometric (T2) | 17.95 / 52.33 | 17.86 / 69.38 | 17.40 / 83.93 | 16.84 / 109.82 |
| Fused L1 + Scale (Fixed 0.2× LR) | 16.44 / 36.22 | 17.05 / 34.18 | 17.14 / 35.01 | 17.10 / 37.09 |
| **Fused L1 + Scale + Piecewise LR (Ours)** | **17.57 / 36.27** | **17.30 / 34.72** | **17.06 / 34.79** | **16.75 / 35.01** |

### 3. Single-System Per-Frame Latency & SE(3) Recovery (`Desk-111`, 640×480)

TUM `fr1/desk` at stride four with every fifth sample held out gives 111 pushes and 27 test views.

- **Latency progression (12 steps/frame, 3-round median over the last 110 pushes):** Initial online wrapper `19.46 ms` P50 (`222` graph builds) → **T1 Persistent** `14.89 ms` (`3` builds, `0` after frame 2) → **+M2 Fused Geometry** `17.51 ms` (MAE `68.87 -> 49.85 mm`) → **+T2 Fast I/O & GPU CUB Seeding** **`13.85 ms` P50 / `19.78 ms` P95** (`49.76 mm` MAE).
- **SE(3) perturbation recovery (6 paired replays, 30 steps):** At prefixes of 35, 65 and 95 pushes, we perturb the last 20 poses in both directions. In-place state retention improves over global reset (`17.14 vs. 16.88 dB`, `54.41 vs. 55.23 mm`) with **0** graph rebuilds (vs. 2).

[Download the ablation and diagnostic summaries](benchmarks/ablations_summary.json).

---

## Acknowledgments and Lineage

Our v1 experimental prototype builds directly upon the Apache-2.0 CUDA infrastructure of:

- **InstantGS** — Jongyoon Kim & Jungdam Won, *InstantGS: Redesigning 3D Gaussian Splatting for Subsecond Training* ([arXiv:2612.29510](https://arxiv.org/abs/2612.29510), [`jonggul2/InstantGS`](https://github.com/jonggul2/InstantGS))
- **Instant2DGS** — Community 2DGS port of InstantGS ([`cskrren/Instant2DGS`](https://github.com/cskrren/Instant2DGS), Apache-2.0 core)

We explicitly separate upstream fast-path rasterizer throughput from our online persistence, streaming I/O, and fused geometric supervision contributions in Section 5.2 of the preprint. We also thank the authors of **2DGS** (Huang et al., SIGGRAPH 2024), **PRBonn 2DGS-SLAM** (Zhong et al., IEEE T-RO 2026), and **NICE-SLAM** for their open-source evaluation protocols.

---

## Citation

If you find this preprint or analysis useful in your research, please cite:

```bibtex
@misc{onlineinstant2dgs2026,
  title  = {Online-Instant2DGS: Fast Online Surface Reconstruction with 2D Gaussian Splatting},
  author = {Junlin Dai},
  year   = {2026},
  howpublished = {\url{https://github.com/DJL1n/Online-Instant2DGS-public}},
  note   = {Preprint v1}
}
```
