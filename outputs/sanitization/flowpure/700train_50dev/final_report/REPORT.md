# Continuous PGD and Gaussian FlowPure — Final Reference Report (700/50/100)

This package is a portable statistics handoff for presentation and Manim
visualization repositories. PNGs are reference sketches; SVGs are
resolution-independent. Rebuild animations directly from `statistics.json`,
`grouped_table.csv`, `accuracy_vs_latency.csv`, `replicates.csv`,
`per_class.csv`, `aggregate_metrics.csv` and `frozen_detector.json` rather than
reading values from raster figures.

For the full **4-sigma (`0.025, 0.05, 0.1, 0.2`) × 3-step (`2, 5, 10`) × 3-seed**
ablation sweep on the 50 development scenes (`2,011` frames), see the companion
package `../dev-full50-20261127-report/` (same schema).

## Experiment

The frozen epoch-16 ResNet-50 BEVFormer-Lite detector was trained from scratch
(with ImageNet ResNet-50 backbone initialization) on all **700 official nuScenes
training scenes** (`28,130` keyframes) and monitored exclusively on **50
development scenes** (`2,011` keyframes) from official validation. Final
evaluation uses the remaining **100 evaluation scenes** (`4,008` keyframes) from
official nuScenes validation (`configs/nuscenes_official_trainval/partition.json`,
seed `42`, SHA256 `f376acf7bc56f0f1720faf204221740f1a9013b28d1873320fd17fec7913ef8c`).
These 100 scenes are an internal evaluation/test partition of official nuScenes
validation (not the official nuScenes test server) and carry prior experimental
exposure from earlier repository development.

`frozen_detector.json` is a portable checkpoint-derived architecture summary
verified against frozen checkpoint SHA256
`920af9d1a26b79aa1b14d381596185d4f9dd25ae909ed31c7ae010eae39c11cd`: width `256`,
`100x100` BEV grid, six BEV encoder layers, six decoder layers, `300` object
queries, six synchronized `450x800` RGB cameras, and up to three prior annotated
keyframes. Each evaluation arm carries its own chronological BEV state and resets
at scene boundaries and gaps.

The fixed digital attack (`pgd-continuous-evaluation-20261126`, replay-verified
`records_sha256`: `4125cb63e6e790a6a458c89741a4743d05c221f238650f24cc71ada4e06947e9`)
modifies `CAM_FRONT` only: classification `Linf` PGD, epsilon `5/255`, step
`0.5/255`, `80` updates, one uniform random start, seed `42`, FP32, full
current-frame decoder gradients, detached prior BEV, continuous attacked history
and zero clean warmup.

The shared compact `FlowVelocityUNet` purifier (`9,504,323` parameters, width
`64`, multipliers `[1, 2, 2, 4]`, two blocks/scale) was trained from scratch for
ten epochs (`26,380` updates, global batch `64`, Adam LR `2e-4` cosine-decayed to
`5e-5`, `sigma_max = 0.3`) on the 700 training scenes only, with development CFM
monitoring on the 50 development scenes (`best/` and `final/` coalesced to
identical SHA256 `3adb4ec31368a0f9c5129afc21f4cc026d37d05f7e3532b366e62e4de4ae5fa9`).
Inference purifies all six cameras with `y + sigma * z` from `t = 1 - sigma / 0.3`
to `1`, final-only `[0, 1]` clamping, camera batch `4`, and FP32/TF32-off
execution. `sigma` is the purifier Gaussian noise standard deviation in RGB
units, **not the attack strength**.

## 100-Scene Evaluation Results (4,008 Frames, 2 Euler Steps)

Baseline diagnostic metrics on the 100 evaluation scenes:
- **Clean**: `mAP = 0.2814`, `mATE = 0.7911`, `mASE = 0.2692`, `mAOE = 0.5615`
- **Bounded random noise (`Linf 5/255`)**: `mAP = 0.2784`, `mATE = 0.7966`, `mASE = 0.2702`, `mAOE = 0.5570`
- **Continuous PGD (`CAM_FRONT`, `5/255`)**: `mAP = 0.1086`, `mATE = 0.8378`, `mASE = 0.2784`, `mAOE = 0.6511` (`-0.1728` mAP / `-61.4%` drop)

Values below are means ± population standard deviations (`ddof=0`) across paired
purifier noise seeds `42/43/44`. Latency values are controlled single-GPU
RTX PRO 6000 measurements (`5` warmup + `30` timed six-camera keyframes, FP32,
TF32 off, camera batch `4`; detector-only baseline `268.2 ms`, `p95 269.8 ms`)
from `../controlled-latency-dev-20261126.json`.

| Setting (2 Euler steps) | Purified-Clean mAP | Purified-PGD mAP | Lost-mAP Recovery (%) | Relative Clean Cost (%) | Purifier ms (p95) | Purifier + Detector ms (p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sigma = 0.025`, 2 steps | `0.2735 ± 0.0009` | `0.2094 ± 0.0001` | `58.35 ± 0.04%` | `2.78 ± 0.31%` | `628.4 (636.1)` | `893.6 (901.3)` |
| **`sigma = 0.05`, 2 steps** | **`0.2623 ± 0.0010`** | **`0.2511 ± 0.0011`** | **`82.47 ± 0.61%`** | **`6.76 ± 0.34%`** | **`638.5 (639.3)`** | **`905.3 (906.7)`** |

- Under the development selection criteria (`<= 10%` relative clean cost and
  `>= 75%` lost-mAP recovery, applied on the 50 development scenes prior to
  opening evaluation scores), all three `sigma = 0.05` step counts qualified on
  development (`2st`: `77.63%` recovery / `8.66%` cost / `905.3 ms`; `5st`:
  `78.23%` / `7.04%` / `1874.9 ms`; `10st`: `77.97%` / `6.51%` / `3482.9 ms`).
- On the 100 evaluation scenes, **`sigma = 0.05` with 2 Euler steps** recovers
  **`82.47%`** of lost mAP (`0.1086 → 0.2511`) at **`6.76%`** relative clean
  cost and **`905.3 ms`** total latency (**3.8× faster** than 10 Euler steps).
  Notably, `pedestrian` AP drops from `0.366` to `0.000` under PGD and recovers
  to **`0.291`** at `sigma = 0.05` (3.0× higher than `0.097` at `sigma = 0.025`).
- **`sigma = 0.025` with 2 Euler steps** preserves benign detection best
  (`2.78%` relative clean cost) at lower attack recovery (`58.35%`).

## Files and Schema Notes

- `statistics.json`: Full portable export (`flowpure_reference_figures_v2`) with
  units, formulas, raw per-seed/per-class values, controlled latency metadata,
  selection record, source hashes and fixed reference metrics.
- `grouped_table.{csv,md}`: Sigma × step summary table with mean ± std quality
  metrics and controlled `mean (p95)` ms latencies.
- `accuracy_vs_latency.{csv,png,svg}`: End-to-end latency versus purified-PGD
  mAP plot and portable source CSV.
- `summary.csv`, `replicates.csv`, `per_class.csv`, `aggregate_metrics.csv`:
  Tidy tabular exports (fractions in `summary.csv` and `replicates.csv`;
  multiply cost/recovery by `100` for percentages; blank cells denote
  unavailable metrics, not zeros).
- `map_vs_sigma`, `cost_vs_recovery`, `per_class_changes`, `localization_errors`
  (`.png`/`.svg`): Reference plots (`cost_vs_recovery` marks the `10%` clean-cost
  and `75%` recovery criteria).
- `frozen_detector.json`: Checkpoint-derived BEVFormer-Lite architecture contract.

## Limitations

- Local prepared-box diagnostics using nuScenes-style matching routines, not
  verified official nuScenes test-server evaluation. `NDS`, `mAVE` and `mAAE`
  are unavailable for this detector architecture.
- Saved attacks target the bare detector; adaptive PGD/EOT is outside scope.
  These results establish non-adaptive saved-attack recovery, not adaptive
  white-box, physical, certified or cross-attack robustness.
- Seed standard deviations measure paired purifier noise variation (`ddof=0`
  across 3 draws over the same 4,008 frames), not scene-level confidence intervals.
- Controlled latency is hardware-specific (single RTX PRO 6000, FP32, TF32 off,
  camera batch `4`) and excludes disk I/O and metric accumulation.
