# CS691 Project: BEVFormer-Lite × FlowPure

<!-- markdownlint-configure-file
{
    "MD013": {
        "line_length": 80,
        "tables": false,
        "code_blocks": false
    },
    "MD033": {
        "allowed_elements": [
            "a", "br", "details", "div", "img", "p", "strong",
            "summary", "table", "td", "tr"
        ]
    }
}
-->

<div align="center">

<p><strong>Temporal 3D perception · Continuous adversarial attacks · Image purification</strong></p>

<p>
  <img alt="Framework: PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
  <img alt="Dataset: nuScenes" src="https://img.shields.io/badge/nuScenes-6_cameras-2563EB?style=flat-square">
  <img alt="Attack: continuous PGD" src="https://img.shields.io/badge/Attack-Continuous_PGD-7C3AED?style=flat-square">
  <img alt="Purifier: Gaussian flow matching" src="https://img.shields.io/badge/Purifier-Gaussian_Flow_Matching-0F766E?style=flat-square">
</p>

<p>
  <a href="#demo">Demos</a> ·
  <a href="#results">Results</a> ·
  <a href="#setup">Quick start</a> ·
  <a href="#train-and-resume">Training</a> ·
  <a href="#adversarial-evaluation">Robustness</a> ·
  <a href="#repository-layout">Code map</a>
</p>

</div>

A transparent PyTorch research pipeline for **six-camera 3D detection on nuScenes**:
train a temporal BEV detector, attack its camera inputs, and measure how much an
inference-time flow purifier recovers. The detector, attention, matching, losses
and training loop are implemented in this repository.

## Demo

[![Animated scene-0013: a square BEV prediction panel beside six synchronized camera views](outputs/demo/readme/scene-0013-bev.gif)](outputs/demo/scene-0013-clean-bev-six-camera.mp4)

<p align="center"><strong>One scene. Six cameras. A shared bird’s-eye view.</strong><br>
Clean observations with predicted 3D boxes · scene-0013 · 20 seconds at 2 fps<br>
<a href="outputs/demo/scene-0013-clean-bev-six-camera.mp4"></a></p>

The left BEV panel is square and matches the height of the camera grid. Camera
rows are front-left / front / front-right and back-right / back / back-left.
BEV uses forward-up orientation: ego forward is up, and ego left is left.
These are synchronized annotated keyframes; the boxes are model predictions.
Solid boxes carry class labels and confidence scores, matching the PGD
comparison videos. Labels sit beside detections instead of in a bottom legend.

<details>
<summary><strong>Watch continuous PGD versus FlowPure recovery</strong></summary>

[![CAM_FRONT predictions: continuous PGD on the left and FlowPure-processed PGD on the right](outputs/demo/readme/continuous-pgd-flowpure-front.gif)](outputs/sanitization/flowpure/cosine/cosine-development-20261117-154331-seed42/pgd-flowpure-six-camera.mp4)

**Left: saved PGD → detector. Right: saved PGD → FlowPure → detector.**
This preview shows the first 40 CAM_FRONT frames from an existing continuous
development comparison (sigma 0.05, seed 42), cropped from the six-camera video.
Each arm carries its own temporal history. It is a qualitative example, separate
from the full evaluation summarized below.

[▶ Full six-camera attack/purification video](outputs/sanitization/flowpure/cosine/cosine-development-20261117-154331-seed42/pgd-flowpure-six-camera.mp4)
· [▶ Clean/purified-clean comparison](outputs/sanitization/flowpure/cosine/cosine-development-20261117-154331-seed42/clean-flowpure-six-camera.mp4)
· [▶ Projected reference-grid demo](outputs/demo/reference-grid-scene-0001-six-camera.mp4)

The GIFs are compressed previews of existing MP4s, not canonical adversarial
observations. Their palettes reserve all ten detection-class colors to match the
MP4 and BEV overlays. Use saved FP32 perturbations for evaluation and replay.
The `export_video_preview` helper in `src.utils.viz` preserves this palette when
creating GIFs from rendered videos.

</details>

## Results

| Evaluation scenes | Unique keyframes | Purifier settings |
| :---: | :---: | :---: |
| **120** | **4,814** | **4 sigmas × 3 seeds** |

Full continuous evaluation is complete. The detector and saved attacks are fixed;
all comparison arms use the same frames with independent temporal memory.
Baseline mAP is **0.283382 clean** and **0.098364 under PGD**.

| Inference sigma | Purified clean mAP ↑ | Purified PGD mAP ↑ | Clean cost ↓ | Lost-mAP recovery ↑ |
| --- | ---: | ---: | ---: | ---: |
| 0.025 | **0.278085** | 0.204349 | **1.87%** | 57.28% |
| **0.05 — selected** | 0.270316 | **0.251696** | 4.61% | **82.87%** |
| 0.10 | 0.248396 | 0.243611 | 12.35% | 78.50% |
| 0.20 | 0.200924 | 0.199265 | 29.10% | 54.54% |

Means across purifier seeds 42/43/44. Sigma controls **purifier Gaussian noise**,
not attack strength. **Sigma 0.05 is the selected setting for final results and
presentation**; 0.025, 0.1 and 0.2 are sigma ablations. This reporting choice follows
the completed comparison; it is not a claim of selection before evaluation.
Clean cost is relative to clean mAP; recovery is the fraction of PGD-lost mAP restored.

<table>
<tr>
<td width="50%">
<a href="outputs/sanitization/flowpure/cosine/final_report/map_vs_sigma.png">
<img alt="Clean and attacked mAP after purification at four sigma values"
src="outputs/sanitization/flowpure/cosine/final_report/map_vs_sigma.png"
width="100%"></a></td>
<td width="50%">
<a href="outputs/sanitization/flowpure/cosine/final_report/cost_vs_recovery.png">
<img alt="Trade-off between relative clean-performance cost and recovered mAP"
src="outputs/sanitization/flowpure/cosine/final_report/cost_vs_recovery.png"
width="100%"></a></td>
</tr>
</table>

[Full report](outputs/sanitization/flowpure/cosine/final_report/REPORT.md) ·
[JSON statistics][statistics] ·
[CSV table](outputs/sanitization/flowpure/cosine/final_report/summary.csv) ·
[Per-class changes][per-class-plot] ·
[Localization errors](outputs/sanitization/flowpure/cosine/final_report/localization_errors.svg)

[statistics]: outputs/sanitization/flowpure/cosine/final_report/statistics.json
[per-class-plot]: outputs/sanitization/flowpure/cosine/final_report/per_class_changes.svg

> These are local prepared-box diagnostics, not official nuScenes leaderboard
> scores. Evaluation scenes are held out from sanitizer development but were used
> for detector validation. Recovery is against saved bare-detector attacks;
> adaptive defended robustness is unestablished. Error bars describe purifier-seed
> variation, not dataset confidence intervals.

## What is included

| Perception | Adversarial evaluation | Purification |
| --- | --- | --- |
| Calibrated six-camera temporal data | Annotation-assisted white-box classification PGD | Gaussian flow matching with a compact U-Net |
| Shared ResNet + FPN + BEV attention | Continuous attacked memory and scene resets | Inference-time RGB processing on all six cameras |
| Hungarian matching and focal/L1 losses | Budget checks, saved deltas and verified replay | Paired clean/PGD evaluation with independent histories |
| DDP, mixed precision and resumable training | Frozen checkpoint and scene partitions | Per-seed statistics, plots and comparison videos |

This is a **BEVFormer-style research baseline**, not an exact reproduction of the
published architecture or leaderboard result. Infrastructure uses PyTorch, SciPy
and the nuScenes devkit; the primary detector does not wrap OpenMMLab models.
The completed comparison uses classification PGD and non-adaptive sanitizer
evaluation. Its frozen configuration is documented below.

## Model and configuration

### BEV perception

<p align="center">
<img src="outputs/demo/readme/manim/bevformer.svg"
alt="BEVFormer-Lite: six cameras, temporal BEV encoder, and 3D detection head" width="100%">
</p>

Six encoder and six decoder layers, matching the frozen checkpoint. Camera
placements in this top-down schematic differ from a first-person camera
montage.

### U-Net flow model

<p align="center">
<img src="outputs/demo/readme/manim/unet.svg"
alt="Compact time-conditioned U-Net with skip concatenations and a residual block" width="100%">
</p>

Channel counts and spatial dimensions match the compact velocity model.
Feature-map textures and the number of drawn planes are illustrative.

### How purification works

<p align="center">
<img src="outputs/demo/readme/manim/purification.svg"
alt="Observed image, Gaussian noise, velocity integration, and detection" width="100%">
</p>

Illustrative transport with seeded bounded perturbation and Gaussian noise
(sigma 0.05), matching the presentation setting; this is not a recorded purifier
trajectory. Training still uses sigma_max 0.3. The final panel shows saved
detector output at the selected sigma 0.05.

### Detector configuration

Training reconstructs historical BEV under `no_grad`, then differentiates through
the current frame. Chronological inference carries BEV within each scene and resets
at scene boundaries or sample-chain gaps. Geometry and Hungarian matching use FP32.
LiDAR paths are retained as auxiliary metadata; LiDAR is not a detector input.

The main terminal preset is [configs/train_BEVFormer.yaml](configs/train_BEVFormer.yaml):

| Setting | Current preset |
| --- | --- |
| Dataset | nuScenes v1.0 trainval annotated keyframes |
| Train / validation | 700 / 150 official scenes |
| Input | Six cameras, 450×800 RGB, three preceding keyframes during training |
| Backbone / width | ResNet50, ImageNet `IMAGENET1K_V1`, 256 channels |
| BEV / range | 100×100; −51.2 to 51.2 m on each ground-plane axis |
| Encoder / decoder | Six layers each; 300 object queries |
| Training | 16 epochs, batch 1 per GPU, accumulation 1, FP16 |
| Validation | Chronological FP32, each epoch, on rank zero |
| Optimization | AdamW, LR 0.0002, backbone LR ×0.1, gradient clipping at 35 |
| Schedule | 500-update warmup followed by cosine decay |

With two GPUs, effective batch size is 2. In general it is
`batch_per_gpu × GPU_count × accumulation_steps`; learning rate is not scaled
automatically. The notebooks declare their own settings and do not load the
terminal YAML. Treat the chosen YAML or saved checkpoint contract as authoritative.

## Setup

Run commands from the repository root. The current local environment uses Python
3.12. [requirements.txt](requirements.txt) is a pinned environment snapshot,
including CUDA-specific packages; installation on other platforms may need a
compatible PyTorch/CUDA environment rather than every platform-specific pin.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.train --config-path configs/train_BEVFormer.yaml --check-config
```

The config check does not load the dataset or pretrained weights. A GPU is needed
for practical full training; CPU execution supports tests and smaller diagnostics.
The download helper also requires `curl`. No dataset, trained checkpoint, or
pretrained backbone download is needed just to inspect CLI options with `--help`.

| Start here | What you need |
| --- | --- |
| Browse demos, plots and exported statistics | This checkout; no GPU, dataset or weights |
| Run unit tests and inspect CLI options | Python environment |
| Train or reproduce inference | Local nuScenes keyframes, the selected configuration and an appropriate GPU allocation; inference also needs the recorded weights |

For an interactive walkthrough:

1. [01_data_preprocessing.ipynb](notebooks/01_data_preprocessing.ipynb): samples,
   calibration, temporal batches, and geometry previews.
2. [02_demo_bevformer.ipynb](notebooks/02_demo_bevformer.ipynb): model components,
   training, checkpoint loading, and validation.
3. [03_adversarial_attacks.ipynb](notebooks/03_adversarial_attacks.ipynb): frozen
   inference, RGB PGD, saved observations, and verified replay.

Select the project environment as the notebook kernel.

## Prepare nuScenes

Obtain **v1.0 trainval metadata and all ten keyframe archives** from the
[nuScenes download page](https://www.nuscenes.org/nuscenes#download).
Put authenticated HTTPS archive URLs, one per line, in `data/nuscenes_urls.txt`.
Preserve signed query parameters. This private file belongs under the ignored
`data/` directory, not in version control.

```bash
mkdir -p data
# Create data/nuscenes_urls.txt with your archive links before this command.
python -m scripts.download --urls-file data/nuscenes_urls.txt --remove-archives

# Alternatively, verify an existing installation.
python -m scripts.download --verify-only --dataroot data
```

The helper resumes retained partial downloads and excludes high-frequency sweeps.
Refresh expired URLs if necessary. `--remove-archives` removes each archive after
extraction; omit it to retain downloaded archives. Verification checks required
keyframe paths and nonempty files, not archive cryptographic integrity.

Expected layout:

```text
data/
├── v1.0-trainval/       # nuScenes metadata JSON tables
├── samples/            # six cameras, LIDAR_TOP, and available radar keyframes
└── maps/               # supplied map files
```

Build the official 700/150 scene manifest required by the training preset:

```bash
python -m scripts.build_manifest --dataroot data \
  --output configs/nuscenes_official_trainval/scenes.json --official-split
```

Existing manifests are protected unless `--overwrite` is supplied. When selecting
a different manifest, update the YAML split counts and experiment paths together.
Use complete scenes to preserve temporal continuity.

## Train and resume

Start with a forward/backward check and small overfit diagnostics before committing
to a long run. The overfit script uses its own diagnostic configuration:

```bash
python -m scripts.overfit --sample-indices 3 10 20 30 --precision fp32
python -m scripts.overfit --scene --precision fp32
```

Measure the configured training path before allocating a full run:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m scripts.train \
  --config-path configs/train_BEVFormer.yaml --num-processes 2 --estimate-only
```

Use GPUs assigned to your allocation. The probe reports projected runtime and
peak memory, compares against `experiment.wall_time_budget_hours`, and restores
training state before a normal run proceeds. Its estimate excludes queueing,
preemption, exports, and changing cluster load; the budget check is informational.

Launch training with local spawning or `torchrun`:

```bash
python -m scripts.train --config-path configs/train_BEVFormer.yaml --num-processes 2

# Equivalent distributed launcher:
torchrun --standalone --nproc-per-node=2 --module scripts.train \
  --config-path configs/train_BEVFormer.yaml
```

Use `--num-processes 1` for one worker or `--device cuda:0` for an explicit single
GPU. The startup estimate runs by default; `--skip-runtime-estimate` skips it.
For long jobs, start `tmux new -s bevformer`, run the command, and detach with
**Ctrl+B, then D**. Reattach with `tmux attach -t bevformer`.

<details>
<summary><strong>Resume training and manage long-running jobs</strong></summary>

Resume using a **full trainer checkpoint** and the same worker count:

```bash
torchrun --standalone --nproc-per-node=2 --module scripts.train \
  --config-path configs/train_BEVFormer.yaml \
  --checkpoint-path logs/EXPERIMENT/BEVFormer/checkpoints/RUN.pt
```

Replace uppercase path placeholders with your run's paths. Full checkpoints
include model/data contracts, optimizer, scheduler, AMP scaler, counters, and
resume state. Bare best-model weights are not equivalent. Architecture, target
filtering, or evaluation-protocol changes require a fresh experiment; resuming
preserves the saved scheduler horizon.

Training logs and metadata live under the configured `logging_dir`. Validation
runs on rank zero over complete scene chains; other workers wait. Logged update
steps count successful optimizer updates, separately from micro-batches and AMP
skips. For a coordinated checkpointed stop of DDP training, send SIGINT to one
worker; terminating the launcher can prevent checkpoint saving.

</details>

## Visualize a checkpoint

Export synchronized videos from a full checkpoint:

```bash
python -m scripts.evaluate \
  --checkpoint-path logs/EXPERIMENT/BEVFormer/checkpoints/RUN.pt \
  --scene scene-0103 --max-frames 20 --layout comparison \
  --output-path outputs/comparison.mp4

python -m scripts.evaluate \
  --checkpoint-path logs/EXPERIMENT/BEVFormer/checkpoints/RUN.pt \
  --scene scene-0103 --max-frames 20 --layout bev-camera \
  --output-path outputs/bev-camera.mp4
```

Choose a scene present in the checkpoint's validation manifest. `comparison`
shows six-camera ground truth beside six-camera predictions. `bev-camera` shows
a square BEV prediction panel on the left and camera predictions on the right.
Exports include an MP4 and a JSON sidecar with checkpoint and frame identities.

Omitting `--checkpoint-path` selects the latest full checkpoint located through
the training YAML. CPU is the default; select an available GPU with `--device`.
`--score-threshold` controls display filtering, and `--fps` controls playback.
These are annotated keyframes, not dense video sweeps. Video export does not
calculate detection metrics. Reusable plotting functions live in `src/utils/viz/`.

## Adversarial evaluation

The detector stays frozen. Attacks modify resized RGB in `[0, 1]` before checkpoint
normalization; geometry and labels remain fixed. The classification pixel attack
is adapted from
[Xie et al., On the Adversarial Robustness of Camera-based 3D Object Detection](https://arxiv.org/pdf/2301.10766).

The current sanitizer baseline uses **classification PGD only**. The completed
`pgd-continuous-evaluation-20261103-213437` corpus contains 4,814 frames from
the 120 evaluation scenes, with independent replay verification. Its settings are
CAM_FRONT, epsilon 5/255, step 0.5/255, 80 updates, one random start, seed 42,
FP32, full current-frame gradients and continuous adversarial history with zero
clean warmup. Use `configs/adversarial/pgd_continuous_evaluation.yaml`
and the matching data/output run directories as the primary references.
Reuse the verified attacks and frozen detector for paired sanitizer comparisons.
Use the saved corpus manifests and run snapshots for experimental identities.

<details>
<summary><strong>Reproduce the frozen baseline and continuous PGD corpus</strong></summary>

### Freeze the baseline

The current freezing utility specifically requires a completed epoch-16 full
checkpoint trained with the official 700/150 split. This restriction is enforced
in code; arbitrary checkpoints are not supported by this interface.

```python
from src.engine import freeze_adversarial_experiment

freeze_adversarial_experiment(
    checkpoint_path='logs/EXPERIMENT/BEVFormer/checkpoints/RUN.pt',
    manifest_path='configs/adversarial/scenes.json',
    source_path='logs/adversarial/bevformer_r50_epoch16/frozen/source.json'
)
```

Existing identical snapshots are retained and conflicts are rejected. Keep the
actual checkpoint: the source JSON records its identity and configuration, not
its weights. The partition contains 30 development and 120 evaluation scenes;
the smoke subset uses complete development scenes. These scenes were previously
used for detector validation, so they are held out from attack/sanitizer tuning,
not an untouched detector test set. Local checkpoint/data artifacts must be supplied
before the example adversarial configs can run on a fresh checkout.

### Continuous pixel PGD

The completed corpus maximizes final-decoder classification loss using 80 PGD
updates and `decoder_gradient_policy: full`. It optimizes input pixels with the
detector frozen and preceding attacked BEV held fixed. Use the saved perturbations
for paired comparisons; regeneration does not retrain the detector.

To reproduce generation and independent replay on complete evaluation scenes,
use the frozen continuous configuration with a distinct output run name:

```bash
python -m scripts.generate_adversarial parallel-corpus \
  --config-path configs/adversarial/pgd_continuous_evaluation.yaml \
  --devices cuda:0 cuda:1 --run-name pgd-continuous-evaluation-reproduction
```

Repeat with the same run name and `--resume` after interruption. Completed
scenes are verified before reuse; generation resumes at scene boundaries.
Preserve the recorded source, configuration and worker schedule for resume.
The matching workflow log contains `status.json` for progress inspection.
Seeds alone do not guarantee bitwise-identical regenerated CUDA attacks;
retain saved perturbations and replay verification for paired comparisons.

</details>

### Identity verification and sanitizer comparison

Verify the identity observation processor on a chronological prefix of saved PGD:

```bash
python -m scripts.evaluate_robustness \
  --config-path configs/adversarial/pgd_continuous_evaluation.yaml \
  --corpus-name pgd-continuous-evaluation-20261103-213437 \
  --run-name identity-check --device cuda:1 --max-samples 2
```

Omit `--max-samples` to verify the complete corpus. Use a new run name each time.
Reports label partial coverage and are written separately from the original
corpus. Identity RGB, predictions, candidate/committed BEV and paired diagnostic
metrics must match exactly; clean/noise/PGD predictions are also checked against
saved records. Full replay compares all three reference arms with the original
pooled metrics and binds its report to current source/configuration metadata.
The processor receives only current RGB and calibration copies, without
labels, attack annotations or clean reference images. The processor uses
neither LiDAR nor previous-state input.

The integrated Gaussian FlowPure sanitizer uses only inference-available camera
images. A shared compact U-Net predicts a flow velocity; Gaussian perturbation
followed by Euler integration produces the processed RGB. Development settings
are frozen before evaluating clean, attacked, sanitized-attacked and sanitized-clean
arms on identical samples with the attack-generation checkpoint.

Reproduce the paired evaluation with the frozen cosine checkpoint:

```bash
python -m scripts.evaluate_robustness \
  --config-path configs/adversarial/pgd_continuous_evaluation.yaml \
  --corpus-name pgd-continuous-evaluation-20261103-213437 \
  --flowpure-config configs/sanitization/flowpure_cosine.yaml \
  --flowpure-checkpoint logs/sanitization/flowpure/cosine/FlowVelocityUNet/best/pid704246_20261115-145626.pt \
  --replicate-seed 42 --run-name my-continuous-flowpure-evaluation --device cuda:0
```

Use distinct run names for seeds 42/43/44. Training uses sigma_max 0.3; inference
sigma changes purifier noise, not the saved PGD perturbation budget. The
sigma-0.05 preset is selected for final result generation. The sigma-0.025,
0.1 and 0.2 presets reproduce the corresponding ablations.

Use continuous chronological inference. Each clean, attacked, sanitized-clean
and sanitized-attacked arm owns its temporal memory and commits its own processed
observation, resetting at scene boundaries and sample-chain gaps. PGD holds the
preceding adversarial state fixed during current-frame optimization, then commits
the selected frame; it does not differentiate through earlier frames or access
future ones. Saved bare-detector attacks measure non-adaptive recovery, not
robustness against attacks optimized through the sanitizer-plus-detector pipeline.

### Results and reference plots

The [final report](outputs/sanitization/flowpure/cosine/final_report/REPORT.md)
summarizes all four inference sigmas on 120 evaluation scenes / 4,814 frames,
with three purifier seeds and verified common reference predictions. It includes
clean cost, lost-mAP recovery, per-class changes and localization errors.

The small JSON/CSV handoff is versioned with the figures. External presentation
importers should read `final_report/statistics.json` (schema
`flowpure_reference_figures_v1`), rather than narrative status descriptions. Its `summary`
contains the four mean rows, `replicates` the per-seed metrics/timings, `per_class`
the per-class values, and `aggregate_metrics` the means and seed standard
deviations. Baselines live in `identity.references`; `units` and `formulas`
define their interpretation. See the final report for the full field mapping.
`final_report/frozen_detector.json` supplies a checkpoint-derived architecture
excerpt: the evaluated detector has **six BEV encoder and six decoder layers**.

Regenerate statistics and reference figures without running inference:

```bash
PYTHONPATH=. MPLBACKEND=Agg python -m scripts.report_flowpure \
  --comparison outputs/sanitization/flowpure/cosine/cosine-continuous-sigma-comparison-20261119-012346.json \
  --output-dir outputs/sanitization/flowpure/cosine/final_report
```

The output includes `statistics.json`, `summary.csv`, `replicates.csv`,
`per_class.csv`, `aggregate_metrics.csv`, 300-DPI PNGs and vector SVGs. These are
a handoff for external Manim animations: use the numerical exports, units and
formulas rather than extracting values from screenshots. Seed standard
deviations are not confidence intervals. Reading the versioned handoff requires
no weights or local experiment
reports. Regeneration requires the original per-seed reports and summary files
referenced by the comparison; these larger local artifacts are not downloaded
automatically. The frozen detector excerpt is separate provenance, preserved by
the report command.

Six-camera plots and videos use front-left/front/front-right above
back-right/back/back-left. Panels move as whole images; pixels are not mirrored
and camera tensor/calibration order is unchanged. `--layout bev-camera` places
a square BEV prediction panel to the left, matching the six-camera grid height.
For a 20-second keyframe clip, pass `--scene scene-0013 --max-frames 40 --fps 2`
and explicitly select the frozen checkpoint. The completed clean example is
[scene-0013](outputs/demo/scene-0013-clean-bev-six-camera.mp4).

## Metrics and limitations

| Output | Meaning |
| --- | --- |
| Training / validation losses | Optimization diagnostics; not directly comparable across different loss contracts |
| mAP, mATE, mASE, mAOE | Local prepared-box detection diagnostics using nuScenes-style metrics |
| NDS, mAVE, mAAE | Unavailable in the current baseline; velocity and attributes are not predicted |

Reported scores use local prepared-box diagnostics; parity with official nuScenes
evaluation is unverified. Do not compare them directly with published BEVFormer
leaderboard scores or treat missing NDS as zero. The evaluated architecture also
differs from the published model.

## Tests

```bash
# Unit and synthetic behavior checks:
PYTHONPATH=. python -m pytest tests -m 'not integration' -q

# Real-data checks with an explicit dataset location:
NUSCENES_DATAROOT=data PYTHONPATH=. python -m pytest tests -m integration -q

# Focus on attack/preprocessing/replay contracts:
PYTHONPATH=. python -m pytest tests/test_adversarial.py -q
```

Coverage includes calibration, BEV alignment, attention, matching/losses, temporal
state, training/resume, metrics, visualization, and attack/replay behavior.
CUDA and dataset-dependent cases require the corresponding resources; unavailable
optional resources can cause skips. An explicitly configured invalid dataset
location fails rather than silently skipping. Test success validates behavior,
not attack effectiveness or model accuracy.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/models/` | Backbone, FPN, attention, BEV encoder, detection head |
| `src/loss/`, `src/optim/` | Matching, losses, optimizer and scheduler utilities |
| `src/engine/` | Training, runtime estimates, temporal inference, evaluation workflows |
| `src/attacks/` | Classification PGD and input-gradient optimization |
| `src/utils/data/`, `src/utils/geometry/`, `src/utils/viz/` | Data, transforms, coordinates, plots/video |
| `src/configs/`, `configs/` | Configuration schemas, reusable YAML, scene manifests |
| `scripts/`, `notebooks/`, `tests/` | CLI entry points, walkthroughs, verification |
| `logs/` | Checkpoints, run metadata, source provenance; pretrained cache in `logs/pretrained/` |
| `outputs/` | Reports, plots, videos, decoded predictions |
| `data/adversarial/` | Saved adversarial observations and replay records |

Within `src/engine/`, `adversarial.py` owns frozen experiment identity and clean
reference evaluation; `adversarial_corpus.py` owns PGD execution and replay;
`adversarial_workflow.py` owns sweeps, settings selection, and workflow reporting;
`evaluator.py` owns checkpoint loading and video export; camera renderers live in
`src/utils/viz/video.py`. `overfit.py` remains the training correctness diagnostic.
Optimizer and scheduler registries share `src/optim/registries.py`.

Datasets, weights and raw run artifacts remain local. Selected demo media and
the small final statistical handoff are versioned for browsing without inference.
Reusable inputs belong under `configs/`; avoid moving or deleting
artifacts belonging to an active workflow. Each CLI exposes additional options
through `python -m scripts.SCRIPT_NAME --help`.
Keep Python code in `scripts/` and `src/`, never under `logs/`. Record source
revisions and hashes in run metadata rather than copying executable backups.

## References

### Papers

[1] Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chonghao Sima, Tong Lu,
Qiao Yu, and Jifeng Dai.
[BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers](https://arxiv.org/abs/2203.17270).
In *European Conference on Computer Vision (ECCV)*, 2022.

[2] Elias Collaert, Abel Rodríguez, Sander Joos, Lieven Desmet, and Vera Rimmer.
[FlowPure: Continuous Normalizing Flows for Adversarial Purification](https://arxiv.org/abs/2505.13280v1).
*arXiv preprint arXiv:2505.13280v1*, 2025.

[3] Shaoyuan Xie, Zichao Li, Zeyu Wang, and Cihang Xie.
[On the Adversarial Robustness of Camera-based 3D Object Detection](https://arxiv.org/abs/2301.10766).
*Transactions on Machine Learning Research*, 2024.

[4] Holger Caesar, Varun Bankiti, Alex H. Lang, Sourabh Vora,
Venice Erin Liong, Qiang Xu, Anush Krishnan, Yu Pan, Giancarlo Baldan,
and Oscar Beijbom.
[nuScenes: A Multimodal Dataset for Autonomous Driving](https://arxiv.org/abs/1903.11027).
In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR)*, pages 11621–11631, 2020.

[5] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le.
[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
In *International Conference on Learning Representations (ICLR)*, 2023.

[6] Alexander Tong, Kilian Fatras, Nikolay Malkin, Guillaume Huguet,
Yanlei Zhang, Jarrid Rector-Brooks, Guy Wolf, and Yoshua Bengio.
[Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482).
*Transactions on Machine Learning Research*, 2024; first preprint, 2023.

[7] Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras,
and Adrian Vladu.
[Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083).
In *International Conference on Learning Representations (ICLR)*, 2018.

[8] Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, and Jifeng Dai.
[Deformable DETR: Deformable Transformers for End-to-End Object Detection](https://arxiv.org/abs/2010.04159).
In *International Conference on Learning Representations (ICLR)*, 2021.

[9] Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier,
Alexander Kirillov, and Sergey Zagoruyko.
[End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872).
In *European Conference on Computer Vision (ECCV)*, pages 213–229, 2020.

[10] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
In *Proceedings of the IEEE Conference on Computer Vision and Pattern
Recognition (CVPR)*, pages 770–778, 2016.

[11] Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He,
Bharath Hariharan, and Serge Belongie.
[Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144).
In *Proceedings of the IEEE Conference on Computer Vision and Pattern
Recognition (CVPR)*, pages 2117–2125, 2017.

[12] Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, and Piotr Dollár.
[Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).
In *Proceedings of the IEEE International Conference on Computer Vision
(ICCV)*, pages 2980–2988, 2017.

[13] Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar,
Stefano Ermon, and Ben Poole.
[Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
In *International Conference on Learning Representations (ICLR)*, 2021.

### Implementation and documentation sources

[14] BEVFormer authors. *Official BEVFormer implementation*.
Referenced components:
[spatial cross-attention](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py),
[temporal self-attention](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/temporal_self_attention.py),
[encoder reference heights](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/encoder.py),
[decoder refinement](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/decoder.py),
and [box utilities](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/core/bbox/util.py).

[15] Deformable DETR authors. *Official Deformable DETR implementation*.
Referenced components:
[multiscale deformable attention](https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/ops/modules/ms_deform_attn.py)
and [Hungarian matcher](https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/matcher.py).

[16] Xie et al. *BEV-Attack implementation*.
[PGD](https://github.com/Daniel-xsy/BEV-Attack/blob/master/mmdet_adv/projects/mmdet3d_plugin/attacks/attacker/pgd.py).

[17] Song et al. *Score SDE PyTorch model implementations*.
[Model source directory](https://github.com/yang-song/score_sde_pytorch/tree/main/models).
Reference for the available DDPM++ implementation in `src/models/flowpure.py`;
the reported Gaussian FlowPure results use the compact U-Net.
