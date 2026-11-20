# BEVFormer-Lite

A repository-owned PyTorch pipeline for temporal, camera-based 3D object detection
on **nuScenes**, with tools for training, visualization, and adversarial evaluation.
The baseline is intended to support later inference-time data sanitization research.

This is a reduced BEVFormer-style implementation, **not an exact reproduction of
the published BEVFormer architecture or leaderboard results**. The model, attention,
matching, and training logic live here; infrastructure uses PyTorch, SciPy, and the
nuScenes devkit rather than wrapping an OpenMMLab detector.

[Setup](#setup) · [Data](#prepare-nuscenes) · [Training](#train-and-resume) ·
[Visualization](#visualize-a-checkpoint) · [Robustness](#adversarial-evaluation) ·
[Tests](#tests) · [Repository layout](#repository-layout)

## What is included

- Six-camera image loading, calibrated resizing, scene manifests, and temporal batches.
- Shared ResNet18/ResNet50, multi-scale FPN, PyTorch deformable sampling, temporal
  BEV attention, and a DETR-style detection head.
- Hungarian matching, focal/L1 losses, mixed precision, gradient accumulation,
  DDP, resumable checkpoints, and measured runtime estimates.
- Chronological validation, detection diagnostics, and camera/BEV video exports.
- White-box classification RGB PGD, saved observation replay, development sweeps,
  and a frozen evaluation workflow.

Gaussian FlowPure sanitization and the continuous full-corpus comparison are
complete. The frozen detector, saved PGD and purifier use independent temporal
states for paired clean/attacked evaluation. The final report includes reproducible
statistics for external visualization; see [results and reference plots](#results-and-reference-plots).
Patch/localization attacks are retired, and adaptive PGD/EOT is outside the
current scope. Saved classification-PGD corpora retain replay compatibility.

## Model and configuration

```text
Six synchronized RGB cameras
    -> shared ResNet backbone -> multi-scale FPN
    -> temporal self-attention + spatial cross-attention on a BEV grid
    -> object-query decoder -> class scores and 3D boxes
```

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
automatically. The smaller ResNet18/128-width defaults and the 180/20 scene manifest
remain available. The notebooks declare their own settings and do not load the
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

The download helper prepares the smaller 180/20 manifest. For the main training
preset, build the separate official split:

```bash
python -m scripts.build_manifest --dataroot data \
  --output configs/nuscenes_official_trainval/scenes.json --official-split
```

For a smaller experiment:

```bash
python -m scripts.build_manifest --dataroot data \
  --output configs/bevformer_lite_180train_20val/scenes.json \
  --subset-size 200 --validation-fraction 0.1 --seed 42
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
BEV ground truth/predictions on the left and camera predictions on the right.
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
`pgd-continuous-evaluation-20261103-213437` corpus contains 4,814 frames from the 120
evaluation scenes, with independent replay verification. Its frozen settings are
CAM_FRONT, epsilon 5/255, step 0.5/255, 80 updates, one random start, seed 42,
FP32, full current-frame gradients and continuous adversarial history with zero
clean warmup. Use `configs/adversarial/pgd_continuous_evaluation.yaml`
and the matching data/output run directories as the primary references.
There is no need to regenerate attacks or retrain the detector to start sanitizer
integration. See [TASKS.md](TASKS.md) for current implementation steps.
Isolated corpora and their reports remain historical diagnostics; active
sanitizer evaluation uses continuous PGD only.

### Freeze the baseline

The current freezing utility specifically requires a completed epoch-16 full
checkpoint trained with the official 700/150 split. This restriction is enforced
in code; it is not yet an arbitrary-checkpoint robustness interface.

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

### Clean reference and pixel PGD

```bash
python -m scripts.evaluate_robustness \
  --config-path configs/adversarial/clean.yaml --subset smoke --device cuda:0

python -m scripts.generate_adversarial diagnostic \
  --config-path configs/adversarial/pgd.yaml --device cuda:0

python -m scripts.generate_adversarial sweep \
  --config-path configs/adversarial/pgd_sweep.yaml --device cuda:0
```

PGD supports camera masks, Linf budgets, step sizes, restarts, and explicit seeds.
For corrected current-frame decoder gradients, explicitly select
`attack.decoder_gradient_policy: full` in PGD YAML. The default
`detached` preserves historical experiments. Changing this policy requires a
new attack run; it preserves clean forward values, detector weights and the
fixed preceding temporal state. PGD optimizes input pixels, so regenerating
attacks does not retrain the detector. The completed primary PGD corpus used
80 iterations; the development YAML's 20-iteration baseline is a separate setting.
Classification maximizes the final decoder classification loss. Full-scene generation supports
isolated, continuous, and burst protocols through `PGDCorpusConfig`; generation/replay uses
`scripts.generate_adversarial corpus` with a corpus YAML. Use the `replay`
subcommand to verify an existing corpus, `report-phases` for attack/recovery
metrics, and `report-repeats` for paired sweep variability. Each subcommand has
its own `--help`; corpus/replay/phase commands require `--config-path`.

The active plan reuses the verified continuous corpora. When new development
coverage is explicitly needed, generate complete scenes and independently replay
each worker shard using the frozen continuous settings:

```bash
python -m scripts.generate_adversarial parallel-corpus \
  --config-path configs/adversarial/pgd_continuous_development_confirmation.yaml \
  --devices cuda:0 cuda:1 --run-name pgd-continuous-development-new
```

Repeat with the same run name and `--resume` after interruption. Completed
scenes are verified before reuse; generation resumes at scene boundaries.
Preserve the recorded source, configuration and worker schedule for resume.
The matching workflow log contains `status.json` for progress inspection.
Seeds alone do not guarantee bitwise-identical regenerated CUDA attacks;
retain saved perturbations and replay verification for paired comparisons.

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
labels, attack annotations or clean reference images. This initial interface uses
neither LiDAR nor previous-state input.

The integrated Gaussian FlowPure sanitizer uses only inference-available camera
images. A shared compact U-Net predicts a flow velocity; Gaussian perturbation
followed by Euler integration produces the processed RGB. Development settings
are frozen before evaluating clean, attacked, sanitized-attacked and sanitized-clean
arms on identical samples with the attack-generation checkpoint.

Run a new full paired evaluation with the retained cosine checkpoint:

```bash
python -m scripts.evaluate_robustness \
  --config-path configs/adversarial/pgd_continuous_evaluation.yaml \
  --corpus-name pgd-continuous-evaluation-20261103-213437 \
  --flowpure-config configs/sanitization/flowpure_cosine_sigma0025.yaml \
  --flowpure-checkpoint logs/sanitization/flowpure/cosine/FlowVelocityUNet/best/pid704246_20261115-145626.pt \
  --replicate-seed 42 --run-name my-continuous-flowpure-evaluation --device cuda:0
```

Use distinct run names for seeds 42/43/44. Training uses sigma_max 0.3; inference
sigma changes purifier noise, not the saved PGD perturbation budget. The
sigma-0.025 preset was development-selected. Additional sigma comparisons are
reported separately without selecting a new setting on held-out results.

Use continuous chronological inference. Each clean, attacked, sanitized-clean
and sanitized-attacked arm owns its temporal memory and commits its own processed
observation, resetting at scene boundaries and sample-chain gaps. PGD holds the
preceding adversarial state fixed during current-frame optimization, then commits
the selected frame; it does not differentiate through earlier frames or access
future ones. Replaying isolated perturbations through attacked history is not
equivalent to generating causal continuous attacks. Historical isolated videos
and reports retain their original protocol labels.
Saved bare-detector attacks measure non-adaptive recovery; adaptive robustness
requires attacks against the full sanitizer-plus-detector pipeline.

### Clean-versus-attacked prediction videos

Run the selected detector on original and saved attacked observations with:

```bash
python -m scripts.evaluate --mode adversarial \
  --corpus data/adversarial/bevformer_r50_epoch16/pgd-primary-phase10-20261011-evaluation \
  --scenes scene-0012 scene-0013 \
  --output-dir outputs/adversarial/bevformer_r50_epoch16/pgd-primary-phase10-20261011-evaluation/videos-new \
  --device cuda:0 --score-threshold 0.3
```

The default weights come from the frozen training run's `best/` save. Supply
`--weights-path` to choose another compatible bare state dictionary. The exporter
records the weight hash and whether its tensors match the attack-generation
checkpoint: different weights make this an attack-transfer comparison. Both
panels use all six cameras for inference and display CAM_FRONT detections, with
identical confidence filtering and isolated clean temporal history. Only MP4s
and JSON provenance/predictions are saved. `--max-frames` limits a chronological
prefix; `--fps` changes playback speed. Existing outputs are never overwritten.
The default `--mode detection` preserves the original ground-truth/prediction
and BEV-camera video layouts.

### Results and reference plots

The [final report](outputs/sanitization/flowpure/cosine/final_report/REPORT.md)
summarizes all four inference sigmas on 120 evaluation scenes / 4,814 frames,
with three purifier seeds and verified common reference predictions. It includes
clean cost, lost-mAP recovery, per-class changes and localization errors.

Regenerate statistics and reference figures without running inference:

```bash
PYTHONPATH=. MPLBACKEND=Agg python -m scripts.report_flowpure \
  --comparison outputs/sanitization/flowpure/cosine/cosine-continuous-sigma-comparison-20261119-012346.json \
  --output-dir outputs/sanitization/flowpure/cosine/final_report
```

The output includes `statistics.json`, `summary.csv`, `replicates.csv`,
`per_class.csv`, `aggregate_metrics.csv`, 300-DPI PNGs and vector SVGs. These are a handoff for external
Manim animations: use the numerical exports, units and formulas rather than
extracting values from screenshots. Seed standard deviations are not confidence
intervals. Original reports/checkpoints must be available locally; ignored
artifacts are not downloaded automatically by this command.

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

Official result conversion and full nuScenes scoring are not yet the primary
reporting path. Do not compare these diagnostics directly with published
BEVFormer leaderboard scores or treat missing NDS as zero. The configurable
architecture and reduced defaults also differ from the published model.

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

Generated artifacts and private dataset files are local, not prerequisites bundled
with the source. Reusable inputs belong under `configs/`; avoid moving or deleting
artifacts belonging to an active workflow. Each CLI exposes additional options
through `python -m scripts.SCRIPT_NAME --help`.
Keep Python code in `scripts/` and `src/`, never under `logs/`. Record source
revisions and hashes in run metadata rather than copying executable backups.

## Development

See [AGENTS.md](AGENTS.md) for design contracts, coding conventions, and the
implementation plan. Keep reusable model/data/attack logic in `src/` and CLI
orchestration in `scripts/`. Preserve tests for geometry, temporal state, and
replay equivalence when changing those contracts.

README documents the supported pipeline and entry points. Detailed experimental
results, timings, and per-run decisions belong in run artifacts, not an accumulating
README changelog. Update README and AGENTS when interfaces, conventions, or plans
change, rather than after each run.
