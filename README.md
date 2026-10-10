# BEVFormer-Lite

A PyTorch research baseline for camera-based 3D object detection on nuScenes.
It combines multi-camera image features with temporal bird's-eye-view (BEV)
memory, with the longer-term goal of supporting inference-time data sanitization.
This is a reduced, repository-owned implementation, not an exact reproduction
of the published BEVFormer model.

## Baseline

Six cameras → shared ResNet18/ResNet50 + FPN → temporal/spatial BEV attention →
DETR-style 3D detection head.

| Component | Training configuration |
| --- | --- |
| Data | nuScenes v1.0 trainval annotated keyframes |
| Split | 180 training / 20 model-validation scenes from the official training split |
| Images | Six RGB views at `[450, 800]` |
| History | Three earlier keyframes from the same scene |
| Image features | FPN strides 16, 32, 64; 128 channels |
| BEV | `[100, 100]` cells spanning `[-51.2, 51.2]` m on both axes |
| Encoder / head | One BEV encoder layer; 300 queries; three decoder layers |
| Training | Batch size 1, gradient accumulation, FP16 on CUDA; FP32 available |

The training notebook selects a larger experiment: **ImageNet
ResNet50, width 256, three encoder layers, six decoder layers**, and two hidden
layers per prediction branch. The 100×100 BEV and 300 queries remain unchanged.
Start with physical batch 1 / accumulation 8; GPU fit has not been measured for
this preset. Six epochs give 5,412 planned updates on the current manifest.
AdamW uses a 0.1 backbone LR multiplier, 500-update linear warmup, then cosine
decay. Explicit `backbone_weights='IMAGENET1K_V1'` downloads official PyTorch
weights into `logs/pretrained`, recording the identifier and SHA256.

The terminal preset in `configs/train_BEVFormer.yaml` selects a separate, larger
R50 experiment: **900×1600 images, 200×200 BEV, six encoder layers, six decoder
layers, 300 queries, and 24 epochs**. It uses all **700 official training scenes
and 150 official validation scenes**, with its own manifest and experiment/artifact
name. Validation runs each epoch; logging runs every 50 updates. Batch
1 per GPU and accumulation 1 give effective batch 2 with two GPUs. This follows
the paper's per-GPU batch and the official configuration's lack of accumulation;
the official eight-GPU launch has global batch 8. This is a local architecture,
not the paper's ResNet101-DCN configuration. Notebooks retain their explicit setup.

Zero-LiDAR/zero-radar-point annotations are excluded by default. Object queries
use standard-deviation-1 initialization to spread initial references. Validation
carries state chronologically through each scene, resetting at boundaries and
sample gaps; overfit diagnostics explicitly retain independent history windows.
Use a fresh run for this changed architecture/data contract. Resume preserves
the original scheduler horizon; changing it starts a different optimization run.

The pipeline includes calibrated resizing, temporal batching, box targets,
PyTorch deformable attention, Hungarian matching, focal/L1 losses, resumable
training, detection diagnostics, and camera/BEV visualizations. Historical frames
run without gradients; geometry and matching use FP32. LiDAR paths are retained
as auxiliary metadata, not model inputs. Backbone pretraining is optional and
recorded explicitly.

Local design choices include a C4/C5/P6 FPN, learned row/column BEV positions,
pose-based planar history warping, and metric-center regression/matching
(`metric_centers_v2`). Camera/level embeddings are enabled; CAN-bus conditioning
is disabled by default. Boxes use ego-frame centers, dimensions, and yaw;
velocity and attributes are not predicted. Training supports one process or DDP through `torchrun`; validation runs on rank zero over complete scene chains.
Reported mAP/mATE/mASE/mAOE are prepared-box diagnostics; official nuScenes
result conversion, full evaluation, and NDS remain future work. Overfit checks
measure memorization, not held-out accuracy.

## Getting started

Run from the repository root with the project environment activated:

```bash
source venv/bin/activate
```

Dependencies are recorded in [requirements.txt](requirements.txt). On a fresh VM,
create the environment with `python3 -m venv venv`, activate it, and install them
with `python -m pip install -r requirements.txt`. Install `curl` for dataset downloads.

Sign in to the [official nuScenes download page](https://www.nuscenes.org/nuscenes#download)
and copy the **v1.0 trainval metadata** link and **all ten keyframe archive** links
into `data/nuscenes_urls.txt`, one full HTTPS URL per line (create `data/` first).
Use the actual download links, including any signed query parameters, not the
webpage URL. This private file is git-ignored through `data/*`. No account password
is passed to the script. Archive filenames are `v1.0-trainval_meta.tgz` and
`v1.0-trainval01_keyframes.tgz` through `v1.0-trainval10_keyframes.tgz`.

```bash
python -m scripts.download --urls-file data/nuscenes_urls.txt --remove-archives
```

The script resumes interrupted downloads, merges archives into the existing layout,
retains keyframe cameras/LiDAR/radar and supplied maps, and excludes sweeps:

```text
data/
├── LICENSE
├── maps/
├── samples/                 # CAM_*, LIDAR_TOP, RADAR_*
└── v1.0-trainval/            # JSON metadata
```

It checks every annotated camera/LiDAR keyframe path and prepares the notebooks'
seed-42 **180/20** scene manifest at
`configs/bevformer_lite_180train_20val/scenes.json`, preserving an existing manifest.
Copy that manifest to the VM to preserve an exact existing selection. Both notebooks
then use `data/` directly. For another disk, pass `--dataroot /path/to/data` and set
`DATA_DIR` in both notebooks to that location.

Downloads temporarily live in `data/.downloads/` (or `--archive-dir`). Allow room
for the extracted dataset plus the largest archive. `--remove-archives` deletes each
archive after successful extraction; omit it to retain the cache for reruns. Deleted
archives are downloaded again on rerun. Refresh expired links in the URL file and
rerun the same command to resume retained partial downloads. Full `_blobs.tgz`
archives are also accepted, but downloading keyframes avoids unnecessary traffic.
Verification checks presence and nonzero size, not cryptographic file integrity.
To check an installation without downloading:

```bash
python -m scripts.download --verify-only --dataroot data
```

Start with the notebooks, using the project's venv kernel:

1. [Data preparation](notebooks/01_data_preprocessing.ipynb): scene selection,
   raw/preprocessed cameras, temporal batches, targets, and geometry checks.
2. [Model and training](notebooks/02_demo_bevformer.ipynb): model walkthrough,
   training with `BEVFormerTrainer`, logs, checkpoint resume, and validation.

Both notebooks declare parameters directly in their cells and use the 180/20
scene split. [train_BEVFormer.yaml](configs/train_BEVFormer.yaml) supplies
the larger terminal experiment configuration to the training CLI and jobs.

## Command-line tools

Create a reproducible scene manifest:

```bash
PYTHONPATH=. python scripts/build_manifest.py \
    --dataroot data --output configs/bevformer_lite_180train_20val/scenes.json \
    --subset-size 200 --validation-fraction 0.1 --seed 42
```

For the full-data terminal preset, build or transfer its separate official manifest:

```bash
python -m scripts.build_manifest --dataroot data \
    --output configs/nuscenes_official_trainval/scenes.json --official-split
```

This uses official validation for model validation, changing the earlier protocol
that reserved it for later sanitization evaluation. The original 180/20 manifest
remains available for the notebooks and previous experiments.

Train from YAML, from the repository root with the environment activated.
Direct execution defaults to at most two visible GPUs:

```bash
python -m scripts.train --config-path configs/train_BEVFormer.yaml
```

Select a worker count with `--num-processes 2`, or use `--num-processes 1` for
one GPU. An explicit `--device cuda:2` also selects a single GPU. CPU execution
uses one worker unless a count is supplied. The equivalent torchrun command is:

```bash
torchrun --standalone --nproc-per-node=2 --module scripts.train \
    --config configs/train_BEVFormer.yaml
```

Use `CUDA_VISIBLE_DEVICES` to select GPUs. CUDA workers use `LOCAL_RANK`;
CPU distributed tests use Gloo. The preset keeps batch 1 and accumulation 1
**per GPU**, giving effective batch 2 on two GPUs. Learning rate is not automatically
scaled. The scheduler horizon is resolved from per-rank batches and accumulation.
Training uses seeded `DistributedSampler` shards, which pad with repeated samples
when the dataset size is not divisible by the worker count.

Before training, the script benchmarks the actual training path and serial
validation, prints projected remaining hours and peak GPU memory, and compares
the total with `experiment.wall_time_budget_hours` (168 hours). It saves
`runtime_estimate.json` in the run directory. Temporary probe updates restore
weights, optimizer, scheduler, scaler, RNG, and counters before training starts.
To measure without starting the full run:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m scripts.train \
    --config-path configs/train_BEVFormer.yaml --num-processes 2 --estimate-only
```

Select only GPUs assigned to your cluster allocation. Use `--benchmark-warmup`,
`--benchmark-updates`, and `--benchmark-validation-batches` to change the default
2 warmup updates, 5 timed updates, and 8 validation batches. Use
`--skip-runtime-estimate` to skip the probe. Timing includes data loading,
temporal history, backward, optimizer updates, and DDP synchronization. It
excludes queueing, preemption, checkpoint/figure writes, full-set metric
finalization, and future changes in cluster load. A short probe establishes
observed memory use, not a worst-case memory bound. The budget comparison is
informational; use `--estimate-only` when deciding whether to start training.

Validate YAML without loading data or downloading weights, or resume a run:

```bash
python -m scripts.train --config configs/train_BEVFormer.yaml --check-config
torchrun --standalone --nproc-per-node=4 --module scripts.train \
    --config configs/train_BEVFormer.yaml --resume logs/EXPERIMENT/BEVFormer/checkpoints/RUN.pt
```

The CLI accepts `experiment`, `split`, `data`, `model`, `loss`, and `train`
sections and rejects unknown options. Relative paths are repository-relative.
`--config-path` and `--checkpoint-path` match the example script; `--config` and
`--resume` remain supported aliases. `--seed` overrides both data and training
seeds; otherwise YAML controls them. `--device` overrides the configured device; CPU selects the explicit
`experiment.cpu_precision: fp32`. Loader fields in `train` override their `data`
counterparts. The manifest must already exist and match the declared split.
The CLI records resolved settings, the manifest, and source revision/status under
`logs/`; result paths use `experiment.output_dir` and are created only on export.

DDP validation and test evaluation run on rank zero with the unwrapped model,
then broadcast complete results. This preserves chronological BEV state, evaluates
each validation sample exactly once, and avoids averaging per-rank AP values.
Validation is currently serial; other GPUs wait. Rank zero alone writes logs,
best weights, and the latest checkpoint. All workers must enter training,
evaluation, and checkpoint saving together. Resume requires the same worker count
and restores each rank's RNG, buffers, and partial-epoch metrics. An automatic
scheduler horizon is restored from the checkpoint, even if the epoch limit changes.
Exact stochastic continuation assumes deterministic data and zero loader workers.

For a long terminal job, run the command inside a tmux session and detach with
Ctrl+B, then D. To request a checkpointed stop of a torchrun job, send SIGINT to
one **worker** PID (`kill -INT PID`); workers finish the accumulation window and
stop together. Interrupting the spawn/torchrun launcher may terminate workers before
a checkpoint can be saved.

Run supervised overfit diagnostics on a CUDA device:

```bash
PYTHONPATH=. python scripts/overfit.py --sample-indices 3 10 20 30 --precision fp32
PYTHONPATH=. python scripts/overfit.py --scene --precision fp32
```

Resume an overfit run with `--resume-dir logs/overfit/<run-directory>`.
Use each script's `--help` for options. Establish small-sample and scene-level
stability before longer training runs.

With `save_ckpt=True`, interrupting either trainer once requests a graceful
stop: it finishes the current update (the full accumulation window for
BEVFormer), saves, and returns. Interrupt again to force exit; unfinished state
is not saved. Resume by constructing a trainer and loading the printed checkpoint.
This handling applies to SIGINT in the main thread, including normal notebook
interrupts; killing the kernel or process cannot save state.

## Repository guide

| Location | Purpose |
| --- | --- |
| `src/models/` | Backbone, FPN, attention, BEV encoder, detection head |
| `src/utils/data/`, `src/utils/geometry/` | Loading, preprocessing, targets, coordinate transforms |
| `src/loss/`, `src/engine/` | Matching, losses, trainers, temporal execution, overfit diagnostics |
| `src/utils/metrics.py`, `src/utils/viz/` | Detection metrics and visualization helpers |
| `configs/` | Reusable YAML inputs and shared JSON scene manifests |
| `logs/` | Training logs, checkpoints, resolved run configuration, provenance |
| `outputs/` | Figures, result tables, diagnostic reports, exported predictions |

Visualization helpers display figures by default. Pass `savefig=path` to also
save a 300-DPI PNG, or `show=False` for headless use; the caller then closes the
returned figure. BEV plots use square, equal-scale metric axes. Optional class
labels enable consistent box colors. BEV feature plots use PCA colors, not road
segmentation; trained features are visualized separately from the initial model.

## Tests

Eight modules group coverage by responsibility: `test_datasets.py`,
`test_geometry.py`, `test_model.py`, `test_loss.py`, `test_trainer.py`,
`test_metrics.py`, `test_visualization.py`, and `test_integration.py`.
Shared fixtures live in `conftest.py`; configuration checks stay with the
components they configure, and overfit checks stay with data, trainer, or metrics.

```bash
PYTHONPATH=. python -m pytest tests -q
# Require a specific installation for real-data checks:
NUSCENES_DATAROOT=data PYTHONPATH=. python -m pytest tests -m integration -q
```

Tests combine synthetic edge cases with installed nuScenes samples. Real-data
and CUDA checks skip when their requirements are unavailable; an explicitly
configured invalid dataset path fails instead of silently skipping.

See [AGENTS.md](AGENTS.md) for implementation contracts and coding conventions.

### Side-by-side checkpoint video

From the repository root, export the first validation scene using the latest full
checkpoint found under the YAML experiment's logging directory:

```bash
venv/bin/python -m scripts.evaluate
```

The MP4 contains two synchronized six-camera mosaics: ground-truth 3D boxes on the
left (solid lines), model predictions on the right (dashed lines). Both panels use
the same class colors. Open the printed MP4 path in a video player; this headless
export does not open a desktop window. Output defaults to
`outputs/<experiment>/<run>/comparison-<timestamp>.mp4`, with an adjacent JSON
containing checkpoint identity, resolved settings, timestamps, and sample tokens.

```bash
venv/bin/python -m scripts.evaluate \
  --checkpoint-path logs/<experiment>/BEVFormer/checkpoints/<run>.pt \
  --scene scene-0103 --max-frames 20 --score-threshold 0.3 \
  --output-path outputs/comparison.mp4
```

Choose a scene from the checkpoint's validation manifest. Omit `--max-frames` for
the complete scene. This uses annotated keyframes at 2 fps by default, not dense
camera sweeps; `--fps` changes playback speed. Inference carries temporal BEV from
the beginning of the scene. Ground truth follows the saved sensor-point and
perception-range filters. This visualization does not calculate detection metrics.

CPU FP32 inference with two CPU threads is the default, so existing training GPUs
remain available. CPU export can be slow. Use `--device cuda:0` only on a GPU you
have available for inference, or change `--cpu-threads`. Model and data settings
come from the full checkpoint, not current YAML edits; bare `best/` weights lack
this contract and are rejected. Use `--dataroot` if the dataset has moved.
Existing output files are never overwritten. No training state is modified.

For a synchronized BEV window on the left and the same six-camera prediction
mosaic on the right, select the BEV layout:

```bash
venv/bin/python -m scripts.evaluate --layout bev-camera --device cuda:1
```

Use an available GPU index, or omit `--device` for CPU export. The left panel
reuses `plot_detection_comparison`: ground truth is solid, predictions are dashed,
class colors match the camera view, and an ego marker identifies the origin.
Axes are current ego x/y in meters with equal scale and fixed perception bounds.
Both panels use the same decoded predictions, confidence threshold, and sample
token on each frame. The JSON sidecar records the selected layout. The original
camera comparison remains available with `--layout comparison` (the default).
For notebook still images, `plot_bev_camera_predictions` is exported from
`src.utils.viz` and supports the standard `savefig` and `show` options.
