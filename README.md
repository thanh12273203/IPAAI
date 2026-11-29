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
  <a href="#setup">Quick start</a> ·
  <a href="#demo">Demos</a> ·
  <a href="#results">Results</a> ·
  <a href="#train-and-resume">Training</a> ·
  <a href="#adversarial-evaluation">Robustness</a> ·
  <a href="#repository-layout">Code map</a>
</p>

</div>

A transparent PyTorch research pipeline for **six-camera 3D detection on nuScenes**:
train a temporal BEV detector, attack its camera inputs, and measure how much an
inference-time flow purifier recovers. The detector, attention, matching, losses
and training loop are implemented in this repository.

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
| Browse architecture illustrations and data previews | This checkout; no GPU, dataset or weights |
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

## Demo

<p align="center">
  <img src="outputs/demo/readme/scene-0013-bev.gif" alt="BEVFormer-Lite clean square BEV and six-camera 3D detections on scene-0013" width="100%">
</p>

**Clean detection (`scene-0013`)**: square BEV + six-camera 3D predictions ([MP4](outputs/demo/scene-0013-clean-bev-six-camera.mp4)).

<p align="center">
  <img src="outputs/demo/readme/continuous-pgd-flowpure-front.gif" alt="Continuous PGD attack versus Gaussian FlowPure purification on CAM_FRONT of scene-0013" width="100%">
</p>

**Continuous PGD vs. FlowPure ($\sigma = 0.05$, $2$ steps)** on `CAM_FRONT` ([MP4](outputs/sanitization/flowpure/700train_50dev/eval-scenes-0012-0013-sigma0p05-steps2-seed42/pgd-flowpure-six-camera.mp4)).

Camera rows use front-left / front / front-right and back-right / back /
back-left. BEV panels show ego forward upward and ego left to the left, with
equal metric axis scales. Prediction videos place a square BEV panel beside the
six-camera grid using consistent class colors, solid boxes and class/confidence
labels (display threshold `0.3`, 40 keyframes at 2 fps).

## Results

The frozen epoch-16 BEVFormer-Lite detector (700 training scenes / 28,130 frames;
50 development scenes / 2,011 frames; 112,488 successful updates across 4 GPUs)
and compact Gaussian FlowPure purifier ($\sigma_{\max} = 0.3$, 10 epochs / 26,380
updates) are evaluated under **continuous `CAM_FRONT` classification PGD**
($L_\infty = 5/255$, 80 updates, zero clean warmup, detached prior BEV).

### 100-Scene Evaluation (4,008 Keyframes, 2 Euler Steps)

Fixed baselines on the 100 internal evaluation scenes (`pgd-continuous-evaluation-20261126`):
**Clean $\text{mAP} = 0.2814$** ($\text{mATE} = 0.7911$, $\text{mASE} = 0.2692$, $\text{mAOE} = 0.5615$),
**Bounded random noise ($5/255$) $\text{mAP} = 0.2784$**,
**Continuous PGD $\text{mAP} = 0.1086$** ($-0.1728$ mAP / $-61.4\%$ drop; $\text{mATE} = 0.8378$, $\text{mASE} = 0.2784$, $\text{mAOE} = 0.6511$).

| Operating point (2 Euler steps, seeds $42, 43, 44$) | Purified-Clean mAP | Purified-PGD mAP | Lost-mAP Recovery | Relative Clean Cost | Purifier ms (p95) | Purifier + Detector ms (p95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\sigma = 0.025$, $2$ steps (low clean cost) | $0.2735 \pm 0.0009$ | $0.2094 \pm 0.0001$ | $58.35 \pm 0.04\%$ | $2.78 \pm 0.31\%$ | $628.4\ (636.1)$ | $893.6\ (901.3)$ |
| **Selected fast preset** ($\sigma = 0.05$, $2$ steps) | $\mathbf{0.2623 \pm 0.0010}$ | $\mathbf{0.2511 \pm 0.0011}$ | $\mathbf{82.47 \pm 0.61\%}$ | $\mathbf{6.76 \pm 0.34\%}$ | $\mathbf{638.5\ (639.3)}$ | $\mathbf{905.3\ (906.7)}$ |

- **$\sigma = 0.05$, $2$ steps** recovers **$82.47\%$** of lost mAP ($0.1086 \to 0.2511$)
  at **$6.76\%$** relative clean cost and **$905.3\ \text{ms}$** end-to-end latency on a
  single RTX PRO 6000 (**$3.8\times$ faster** than $10$ Euler steps at $3482.9\ \text{ms}$;
  detector-only baseline $268.2\ \text{ms}$, p95 $269.8\ \text{ms}$).
- Per-class impact is sharpest on vulnerable road users: **`pedestrian` AP**
  drops from $0.366$ to $0.000$ under PGD and recovers to **$0.291$** at
  $\sigma = 0.05$ ($3.0\times$ higher than $0.097$ at $\sigma = 0.025$); `barrier`
  recovers $0.025 \to 0.335$ (vs. $0.372$ clean) and `car` recovers $0.320 \to 0.459$
  (vs. $0.488$ clean).
- **$\sigma = 0.025$, $2$ steps** preserves benign mAP best ($2.78\%$ clean cost) at
  substantially lower attack recovery ($58.35\%$).
- Full 100-scene tables, per-class CSVs and structured JSON metrics:
  [final_report/REPORT.md](outputs/sanitization/flowpure/700train_50dev/final_report/REPORT.md)
  and [final_report/statistics.json](outputs/sanitization/flowpure/700train_50dev/final_report/statistics.json).

### 50-Scene Development Selection & Solver-Step Ablation (2,011 Keyframes)

All **4 inference sigmas ($\sigma \in \{0.025, 0.05, 0.1, 0.2\}$) $\times$ 3 Euler step counts
($2, 5, 10$) $\times$ 3 paired seeds ($42, 43, 44$)** ($36$ runs) were evaluated on the
separate 50-scene development set before opening evaluation scores (dev
baselines: clean $\text{mAP} = 0.2560$, random noise $0.2516$, PGD $0.0914$, drop
$0.1646$). Under $\le 10\%$ relative clean cost and $\ge 75\%$ lost-mAP recovery,
only $\sigma = 0.05$ qualified across all three step counts ($5$ steps led $2$ steps by
$+0.0010$ mAP at $2.1\times$ higher total latency):

| $\sigma$ | Purified-PGD mAP ($2 / 5 / 10$ st) | Lost-mAP Recovery ($2 / 5 / 10$ st) | Relative Clean Cost ($2 / 5 / 10$ st) | Total ms/frame ($2 / 5 / 10$ st) |
| ---: | :---: | :---: | :---: | :---: |
| $0.025$ | $0.1890 \thinspace/\thinspace 0.1834 \thinspace/\thinspace 0.1812$ | $59.29\% \thinspace/\thinspace 55.92\% \thinspace/\thinspace 54.54\%$ | $3.54\% \thinspace/\thinspace 2.73\% \thinspace/\thinspace 2.26\%$ | $893.6 \thinspace/\thinspace 1868.0 \thinspace/\thinspace 3479.9$ |
| $\mathbf{0.05}$ | $\mathbf{0.2192 \thinspace/\thinspace 0.2202 \thinspace/\thinspace 0.2197}$ | $\mathbf{77.63\% \thinspace/\thinspace 78.23\% \thinspace/\thinspace 77.97\%}$ | $\mathbf{8.66\% \thinspace/\thinspace 7.04\% \thinspace/\thinspace 6.51\%}$ | $\mathbf{905.3 \thinspace/\thinspace 1874.9 \thinspace/\thinspace 3482.9}$ |
| $0.10$ | $0.2070 \thinspace/\thinspace 0.2114 \thinspace/\thinspace 0.2116$ | $70.24\% \thinspace/\thinspace 72.91\% \thinspace/\thinspace 73.03\%$ | $17.86\% \thinspace/\thinspace 15.61\% \thinspace/\thinspace 15.38\%$ | $909.5 \thinspace/\thinspace 1867.5 \thinspace/\thinspace 3478.0$ |
| $0.20$ | $0.1535 \thinspace/\thinspace 0.1625 \thinspace/\thinspace 0.1636$ | $37.75\% \thinspace/\thinspace 43.22\% \thinspace/\thinspace 43.89\%$ | $39.94\% \thinspace/\thinspace 36.37\% \thinspace/\thinspace 35.43\%$ | $910.0 \thinspace/\thinspace 1867.4 \thinspace/\thinspace 3475.7$ |

$$
\text{Relative Clean Cost} = \frac{\text{mAP}_{\text{clean}} - \text{mAP}_{\text{sanitized clean}}}{\text{mAP}_{\text{clean}}}
$$

$$
\text{Lost-mAP Recovery} = \frac{\text{mAP}_{\text{sanitized PGD}} - \text{mAP}_{\text{PGD}}}{\text{mAP}_{\text{clean}} - \text{mAP}_{\text{PGD}}}
$$

Uncertainties are population standard deviations (`ddof=0`) across paired
purifier noise seeds $42, 43, 44$, not scene-level confidence intervals. The 100
evaluation scenes are an internal evaluation/test partition of official nuScenes
validation with prior experimental exposure, not the official nuScenes test
server. Saved bare-detector attacks establish non-adaptive recovery only;
adaptive PGD/EOT, physical robustness and `NDS/mAVE/mAAE` are outside scope.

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
The experiment uses classification PGD and non-adaptive sanitizer evaluation.
Its configuration and evaluation policy are defined before training.

## Model and configuration

### BEV perception

<p align="center">
<img src="outputs/demo/readme/manim/bevformer.svg"
alt="BEVFormer-Lite: six cameras, temporal BEV encoder, and 3D detection head" width="100%">
</p>

Six encoder and six decoder layers, matching the detector configuration. Camera
placements in this top-down schematic differ from a first-person camera
montage.

### U-Net flow model

<p align="center">
<img src="outputs/demo/readme/manim/unet.svg"
alt="Compact time-conditioned U-Net with skip concatenations and residual blocks"
width="100%">
</p>

Channel counts and spatial dimensions match the compact velocity model.
Feature-map textures and the number of drawn planes are illustrative.

### How purification works

<p align="center">
<img src="outputs/demo/readme/manim/purification.svg"
alt="Observed image, Gaussian noise, velocity integration, and detection" width="100%">
</p>

Illustrative transport with Gaussian noise; the drawing is not a measured
purifier trajectory or an evaluation result. Training uses sigma_max 0.3;
inference sigma is chosen using the development procedure below.

### Detector configuration

Training reconstructs historical BEV under `no_grad`, then differentiates through
the current frame. Chronological inference carries BEV within each scene and resets
at scene boundaries or sample-chain gaps. Geometry and Hungarian matching use FP32.
LiDAR paths are retained as auxiliary metadata; LiDAR is not a detector input.

The main terminal preset is [configs/train_BEVFormer.yaml](configs/train_BEVFormer.yaml):

| Setting | Current preset |
| --- | --- |
| Dataset | nuScenes v1.0 trainval annotated keyframes |
| Train / development / evaluation | 700 / 50 / 100 scenes |
| Input | Six cameras, 450×800 RGB, three preceding keyframes during training |
| Backbone / width | ResNet50, ImageNet `IMAGENET1K_V1`, 256 channels |
| BEV / range | 100×100; −51.2 to 51.2 m on each ground-plane axis |
| Encoder / decoder | Six layers each; 300 object queries |
| Training | 16 epochs, batch 1 per GPU, accumulation 1, FP16 |
| Validation | Chronological FP32, each epoch, on rank zero |
| Optimization | AdamW, LR 0.0002, backbone LR ×0.1, gradient clipping at 35 |
| Schedule | 500-update warmup followed by cosine decay |

With four GPUs, effective batch size is 4. In general it is
`batch_per_gpu × GPU_count × accumulation_steps`; learning rate is not scaled
automatically. The notebooks declare their own settings and do not load the
terminal YAML. Treat the chosen YAML or saved checkpoint contract as authoritative.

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

Build or verify the pretraining partition required by the active training preset:

```bash
python -m scripts.build_manifest --dataroot data \
  --output configs/nuscenes_official_trainval/scenes.json \
  --experiment-partition configs/nuscenes_official_trainval/partition.json --seed 42
```

The independent partition refuses `--overwrite`; identical files are reused and
conflicts fail. It records official membership, metadata hashes, complete sample
chains and descriptive location/weather coverage, without score-based selection.
The detector manifest includes only 700 training and 50 development scenes.

| Partition | Scenes | Annotated keyframes | Use |
| --- | ---: | ---: | --- |
| Training | 700 | 28,130 | Detector and purifier optimization |
| Development | 50 | 2,011 | Monitoring and purifier selection |
| Evaluation | 100 | 4,008 | Frozen final comparison and ablations |

The [partition](configs/nuscenes_official_trainval/partition.json) uses seed 42
and a deterministic shuffle of sorted official validation scenes. Checkpoint
selection, search budget, seeds, thresholds and reporting are frozen before
opening evaluation scores. The 100 scenes form an internal evaluation/test
partition of official validation, not the official nuScenes test set; these
scenes have prior experimental exposure.

## Train and resume

Start with a forward/backward check and small overfit diagnostics before committing
to a long run. The overfit script uses its own diagnostic configuration:

```bash
python -m scripts.overfit --sample-indices 3 10 20 30 --precision fp32
python -m scripts.overfit --scene --precision fp32
```

Measure the configured training path before allocating a full run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m scripts.train \
  --config-path configs/train_BEVFormer.yaml --num-processes 4 --estimate-only
```

Use GPUs assigned to your allocation. The probe reports projected runtime and
peak memory, compares against `experiment.wall_time_budget_hours`, and restores
training state before a normal run proceeds. Its estimate excludes queueing,
preemption, exports, and changing cluster load; the budget check is informational.

Launch training with local spawning or `torchrun`:

```bash
python -m scripts.train --config-path configs/train_BEVFormer.yaml --num-processes 4

# Equivalent distributed launcher:
torchrun --standalone --nproc-per-node=4 --module scripts.train \
  --config-path configs/train_BEVFormer.yaml
```

The preset requires global batch four. A single-worker run needs accumulation
four to preserve that batch and schedule; setting only `--num-processes 1` is
insufficient. The startup estimate runs by default; `--skip-runtime-estimate`
skips it.
For long jobs, start `tmux new -s bevformer`, run the command, and detach with
**Ctrl+B, then D**. Reattach with `tmux attach -t bevformer`.

<details>
<summary><strong>Resume training and manage long-running jobs</strong></summary>

Resume using a **full trainer checkpoint** and the same worker count:

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.train \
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

## Train the purifier

Gaussian FlowPure uses the same 700 training scenes and validates only on the
50 development scenes. Start both models from seeded initialization; the
detector additionally uses its declared ImageNet backbone weights. Resume only
from the same experiment. Do not initialize the purifier from existing weights.

The preset is [configs/sanitization/flowpure.yaml](configs/sanitization/flowpure.yaml):

| Setting | Value |
| --- | --- |
| Velocity model | Width-64 compact U-Net, multipliers `[1, 2, 2, 4]`, two blocks per scale |
| Training | Ten epochs, FP32, Adam LR 2e-4, cosine decay to 5e-5 |
| Global batch | 64: four images per GPU × four GPUs × accumulation four |
| Objective | Gaussian flow matching, sigma_max 0.3, velocity MSE |
| Training / validation noise seeds | 42 / 43 |
| Inference | All six cameras, 2/5/10 Euler intervals (2 in selected preset), camera batch four, FP32/TF32 off |

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.train_flowpure \
  --config-path configs/sanitization/flowpure.yaml --profile-only

torchrun --standalone --nproc-per-node=4 --module scripts.train_flowpure \
  --config-path configs/sanitization/flowpure.yaml --train
```

Run the training command at Stage 3. Scheduler horizons are computed from the
actual loader and successful optimizer updates. Use four GPUs for both models;
the detector has 112,528 planned updates over 16 epochs and the purifier has
26,380 over ten epochs. Runtime depends on measured four-GPU throughput and
serial development validation. Profile before launch; the one-week budget is
informational. Detailed checks are in the
per-run `runtime_estimate.json` reports under the configured log/output folders.

Compare the best development-CFM checkpoint and completed epoch-ten checkpoint
at sigmas **0.025, 0.05, 0.1, 0.2** and **2, 5, 10** Euler intervals with
inference seeds **42, 43, 44**. Identical checkpoint hashes share one evaluation
(here `best/` and `final/` coalesced to SHA256 `3adb4ec31368...`, yielding 36
development comparisons). Candidates must achieve mean relative clean cost at
most 10% and lost-mAP recovery at least 75%. Maximize purified-PGD mAP, breaking
ties by lower clean cost, lower controlled purifier latency and fixed candidate
order.

`flowpure.yaml` defines the training recipe and `sigma=0.025` candidate;
`flowpure_sigma005.yaml` (`sigma=0.05`, `steps=2`), `flowpure_sigma010.yaml`,
and `flowpure_sigma020.yaml` are inference presets sharing the same trained
weights. Final evaluation tests the two 2-step operating points (`sigma=0.05`
and `sigma=0.025`) across seeds `42/43/44` on the 100 evaluation scenes.

## Visualize a checkpoint

Export synchronized videos from a full checkpoint:

```bash
python -m scripts.evaluate \
  --checkpoint-path logs/bevformer_r50_700train_50dev/BEVFormer/checkpoints/20261122-024307-212330.pt \
  --partition configs/nuscenes_official_trainval/partition.json --subset evaluation \
  --scene scene-0013 --max-frames 40 --layout comparison \
  --output-path outputs/comparison.mp4

python -m scripts.evaluate \
  --checkpoint-path logs/bevformer_r50_700train_50dev/BEVFormer/checkpoints/20261122-024307-212330.pt \
  --partition configs/nuscenes_official_trainval/partition.json --subset evaluation \
  --scene scene-0013 --max-frames 40 --layout bev-camera \
  --output-path outputs/bev-camera.mp4
```

Choose a scene present in the checkpoint's validation manifest, or supply
`--partition` and `--subset evaluation` for evaluation scenes. `comparison`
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

Classification PGD attacks **CAM_FRONT** with RGB Linf epsilon **5/255**, step
**0.5/255**, **80 updates**, one uniform random start and seed 42. Optimization
uses FP32 and full current-frame decoder gradients. Other camera inputs are
unchanged. Continuous attacked history starts with zero clean warmup; each
frame's candidate perturbations share the preceding detached BEV, and only the
selected candidate commits state. No gradients traverse earlier frames.

Generate separate complete-scene corpora for development and evaluation, using
the same frozen epoch-16 detector. Save FP32 perturbations and independently
verify replay before paired sanitizer comparisons. Evaluation corpus performance
remains unopened until purifier selection is frozen.

<details>
<summary><strong>Freeze the detector and generate continuous PGD</strong></summary>

### Freeze the baseline

Bind the completed epoch-16 700/50 checkpoint to the
independent partition frozen before training. The saved training/development
identities and chronological sample order must match exactly:

```python
from src.engine import freeze_adversarial_experiment

freeze_adversarial_experiment(
    checkpoint_path='logs/EXPERIMENT/BEVFormer/checkpoints/RUN.pt',
    manifest_path='configs/nuscenes_official_trainval/partition.json',
    source_path='logs/adversarial/bevformer_r50_700train_50dev/frozen/source.json',
    partition_path='configs/nuscenes_official_trainval/partition.json'
)
```

Existing identical snapshots are retained and conflicts are rejected. Keep the
actual checkpoint: the source JSON records its identity and configuration, not
its weights. The same immutable partition serves purifier training and later
attack inference. Evaluation inference explicitly loads the 100-scene population;
it cannot be inferred from the detector's 50-scene validation manifest.

Generate the development and evaluation corpora at Stage 2:

```bash
python -m scripts.generate_adversarial parallel-corpus \
  --config-path configs/adversarial/pgd_continuous_development.yaml \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 --run-name pgd-continuous-development

python -m scripts.generate_adversarial parallel-corpus \
  --config-path configs/adversarial/pgd_continuous_evaluation.yaml \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 --run-name pgd-continuous-evaluation
```

Keep evaluation performance reports and videos unopened until the Stage 3
selection record is frozen. Generation/replay integrity checks may run earlier.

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
  --corpus-name pgd-continuous-evaluation \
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

After development selection, evaluate the frozen checkpoint and selected preset:

```bash
python -m scripts.evaluate_robustness \
  --config-path configs/adversarial/pgd_continuous_evaluation.yaml \
  --corpus-name pgd-continuous-evaluation-20261126 \
  --flowpure-config configs/sanitization/flowpure_sigma005.yaml \
  --flowpure-checkpoint logs/sanitization/flowpure/700train_50dev/FlowVelocityUNet/best/pid2104340_20261126-040535.pt \
  --flowpure-steps 2 --replicate-seed 42 \
  --run-name eval-full100-20261129-sigma0p05-steps2-seed42 --device cuda:0
```

Use distinct run names for seeds 42/43/44. Training uses `sigma_max=0.3`;
inference `sigma` sets purifier noise standard deviation, not the saved PGD
perturbation budget. Measure controlled per-keyframe latency with
`--benchmark-latency` and apply the development selection rule with
`--select-development`.

Use continuous chronological inference. Each clean, attacked, sanitized-clean
and sanitized-attacked arm owns its temporal memory and commits its own processed
observation, resetting at scene boundaries and sample-chain gaps. PGD holds the
preceding adversarial state fixed during current-frame optimization, then commits
the selected frame; it does not differentiate through earlier frames or access
future ones. Saved bare-detector attacks measure non-adaptive recovery, not
robustness against attacks optimized through the sanitizer-plus-detector pipeline.

### Results and reference plots

Export the final comparison's statistics and reference figures without rerunning
inference:

```bash
PYTHONPATH=. MPLBACKEND=Agg python -m scripts.report_flowpure \
  --comparison outputs/sanitization/flowpure/700train_50dev/eval-full100-20261129-comparison.json \
  --latency outputs/sanitization/flowpure/700train_50dev/controlled-latency-dev-20261126.json \
  --selection outputs/sanitization/flowpure/700train_50dev/dev-full50-20261128-selection.json \
  --output-dir outputs/sanitization/flowpure/700train_50dev/final_report
```

The output includes `statistics.json`, `summary.csv`, `replicates.csv`,
`per_class.csv`, `aggregate_metrics.csv`, 300-DPI PNGs and vector SVGs. The
schema `flowpure_reference_figures_v2` provides aggregate rows in `summary`,
grouped sigma-by-step rows in `grouped_summary`, seed values in `replicates`,
class values in `per_class` and reference predictions in `identity.references`;
`units` and `formulas` define their interpretation.

Generate these artifacts after the final paired evaluation. Include the actual
checkpoint-derived architecture and hashes alongside the report. Seed standard
deviations describe inference-noise variation, not scene confidence intervals.

Six-camera videos use front-left/front/front-right above back-right/back/back-left.
Pixels are not mirrored and camera tensor/calibration order is unchanged.
`--layout bev-camera` places a square BEV prediction panel to the left, matching
the camera grid height. Use 40 annotated keyframes at 2 fps for a 20-second clip,
selecting the first two scene names in lexicographic order within each partition.

## Metrics and limitations

| Output | Meaning |
| --- | --- |
| Training / validation losses | Optimization diagnostics; not directly comparable across different loss contracts |
| mAP, mATE, mASE, mAOE | Local prepared-box detection diagnostics using nuScenes-style metrics |
| NDS, mAVE, mAAE | Unavailable in the current baseline; velocity and attributes are not predicted |

Reported scores use local prepared-box diagnostics; parity with official nuScenes
evaluation is unverified. Do not compare them directly with published BEVFormer
leaderboard scores or treat missing NDS as zero. The detector architecture also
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

Datasets, weights and raw run artifacts remain local. Architecture illustrations,
final media and summary metric reports are versioned under `outputs/`.
Reusable inputs belong under `configs/`; avoid moving or deleting
artifacts belonging to an active workflow. Each CLI exposes additional options
through `python -m scripts.SCRIPT_NAME --help`.
Keep Python code in `scripts/` and `src/`, never under `logs/`. Record source
revisions and hashes in run metadata rather than copying executable backups.

## References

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
In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 11621–11631, 2020.

[5] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le.
[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
In *International Conference on Learning Representations (ICLR)*, 2023.

[6] Alexander Tong, Kilian Fatras, Nikolay Malkin, Guillaume Huguet,
Yanlei Zhang, Jarrid Rector-Brooks, Guy Wolf, and Yoshua Bengio.
[Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482).
*Transactions on Machine Learning Research*, 2023.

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
In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 770–778, 2016.

[11] Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He,
Bharath Hariharan, and Serge Belongie.
[Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144).
In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 2117–2125, 2017.

[12] Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, and Piotr Dollár.
[Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).
In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pages 2980–2988, 2017.

[13] Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar,
Stefano Ermon, and Ben Poole.
[Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
In *International Conference on Learning Representations (ICLR)*, 2021.
