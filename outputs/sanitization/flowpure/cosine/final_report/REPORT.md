# Continuous PGD and Gaussian FlowPure — final reference report

This package is a statistics handoff for a separate Manim repository. PNGs are
reference sketches; SVGs are resolution-independent. Rebuild animations from
`statistics.json`, `replicates.csv` and `per_class.csv`, rather than reading values
from raster figures. No HTML index or frame-by-frame image exports are required.

## Experiment

The frozen epoch-16 ResNet-50 BEVFormer-Lite detector was evaluated on 120
nuScenes scenes / 4,814 unique keyframes. These scenes were held out from
sanitizer development, but were previously part of detector validation.
Each observation contains six synchronized 450x800 camera images. Each arm
carries its own chronological BEV and resets at scene boundaries/gaps.

The fixed digital attack modifies CAM_FRONT only: classification Linf PGD,
epsilon 5/255, step 0.5/255, 80 updates, one random start, seed 42, FP32,
full current-frame decoder gradients and zero clean warmup. Previous BEV is
fixed/detached during each frame's optimization; selected adversarial history
propagates forward. There is no joint sequence backpropagation.

The shared compact U-Net was trained from scratch for ten epochs using Gaussian
flow matching, sigma_max 0.3, and cosine learning-rate decay. It purifies all six
cameras. Inference uses ten Euler intervals, camera batches of four, FP32 and
TF32 disabled for the purifier. Only inference sigma varies here. Sigma is the
standard deviation of purifier noise in RGB units, **not the attack strength**.
The underlying saved PGD corpus is identical in every row.

## Final results

Baseline diagnostic mAP: clean **0.283382**, bounded random noise **0.278362**,
continuous PGD **0.098364**. Values below are means across purifier seeds 42/43/44.

| Inference sigma | Purified clean mAP | Purified PGD mAP | Relative clean cost | Lost-mAP recovery |
| --- | --- | --- | --- | --- |
| 0.025 | 0.278085 | 0.204349 | 1.87% | 57.28% |
| 0.05 | 0.270316 | 0.251696 | 4.61% | 82.87% |
| 0.10 | 0.248396 | 0.243611 | 12.35% | 78.50% |
| 0.20 | 0.200924 | 0.199265 | 29.10% | 54.54% |

- Sigma 0.025 preserves benign detection best. It was selected on development
  data using predeclared mean clean cost <=5% and lost-mAP recovery >=50%, then
  confirmed on 30 separate development scenes before full evaluation.
- Sigma 0.05 gives the strongest observed attacked-image recovery in this
  additional held-out comparison. This observation does not retroactively
  replace the development-selected setting.
- Increasing sigma beyond 0.05 reduces both clean and attacked performance.
  Similar purified-clean and purified-PGD scores at 0.2 occur alongside a large
  loss of benign performance; similarity alone is not evidence of a good defense.
- All twelve reports passed saved-prediction/reference checks. Their sample
  ordering, detector/purifier identities and corpus identities agree. Reports
  are hashed in `statistics.json`; historical results were not overwritten.

## Plot meanings and animation guidance

1. `map_vs_sigma`: purified-clean/PGD mAP, with clean and PGD horizontal baselines.
   Points show measured sigmas; connecting lines are visual guides, not measurements
   at intermediate settings. Error bars are population standard deviations across
   three seeds, not confidence intervals or dataset uncertainty.
2. `cost_vs_recovery`: percent benign cost versus percent recovery of lost mAP.
   Small translucent points are seeds; solid points are means. The 5% vertical
   and 50% horizontal lines are predeclared development progression criteria,
   not official benchmark requirements. The favorable direction is left/up.
3. `per_class_changes`: mean AP differences in percentage points. Left compares
   purified clean against clean; right compares purified PGD against PGD. Color
   ranges are independently scaled and labeled; use the numeric CSV values when
   comparing magnitudes between panels. This reveals effects hidden by class averages.
4. `localization_errors`: mATE (metres), mASE (unitless), mAOE (radians); lower is
   better. These are errors on matched detections under the nuScenes-style TP
   protocol. The matched populations can change, so a lower TP error alone does
   not demonstrate better detection coverage. Discuss these alongside mAP.

`statistics.json` contains units, formulas, raw per-seed/per-class values,
source hashes, sample identities and the fixed reference metrics. `replicates.csv`
has one row per sigma/seed/arm; paired clean-cost/recovery columns repeat across
arms, so select one arm before aggregating these. `per_class.csv` has one row per
sigma/seed/arm/class. CSV missing values denote unavailable metrics, not zeros.
`aggregate_metrics.csv` supplies means and population standard deviations for each
sigma/arm/metric. `summary.csv` contains fractions; multiply costs/recovery by 100 for percentage
labels. Class AP differences multiply `(purified AP - reference AP)` by 100.

Runtime values in `replicates.csv` are measured seconds per six-camera keyframe,
not camera-image seconds or real-time throughput. They are hardware/contention
specific. Seed statistics represent three stochastic trajectories over the same
4,814 frames, not 14,442 independent samples. A scene-level uncertainty analysis
would require suitable scene-level prediction data and is not supplied here.

## Limits

These are local prepared-box diagnostics using official metric routines, not
verified end-to-end official nuScenes scores. NDS, mAVE and mAAE are unavailable.
The saved attacks target the bare detector. Adaptive PGD/EOT was removed from
scope: no claim of adaptive white-box robustness, physical robustness,
cross-attack generalization or certified worst-case protection follows.

## Rebuild

From the repository root:

```bash
PYTHONPATH=. MPLBACKEND=Agg python -m scripts.report_flowpure \
  --comparison outputs/sanitization/flowpure/cosine/cosine-continuous-sigma-comparison-20261119-012346.json \
  --output-dir outputs/sanitization/flowpure/cosine/final_report
```

This verifies original report hashes and comparison identities, then rebuilds the
JSON/CSV and PNG/SVG reference artifacts. It does not run inference or overwrite
source evaluation reports. This narrative remains an authored interpretation.
