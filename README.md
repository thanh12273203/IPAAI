# BEVFormer-Lite

A PyTorch research baseline for camera-based 3D object detection on nuScenes.
It combines multi-camera image features with temporal bird's-eye-view (BEV)
memory, with the longer-term goal of supporting inference-time data sanitization.
This is a reduced, repository-owned implementation, not an exact reproduction
of the published BEVFormer model.

## Baseline

Six cameras → shared ResNet18 + FPN → temporal/spatial BEV attention →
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
velocity and attributes are not predicted. Training currently uses one process.
Reported mAP/mATE/mASE/mAOE are prepared-box diagnostics; official nuScenes
result conversion, full evaluation, and NDS remain future work. Overfit checks
measure memorization, not held-out accuracy.

## Getting started

Run from the repository root with the project environment activated:

```bash
source venv/bin/activate
```

Dependencies are recorded in [requirements.txt](requirements.txt). Download and
extract nuScenes separately: the default layout expects metadata under
`data/v1.0-trainval/` and keyframe camera/LiDAR files under `data/samples/`.
Non-keyframe sweeps are not required.

Start with the notebooks, using the project's venv kernel:

1. [Data preparation](notebooks/01_data_preprocessing.ipynb): scene selection,
   raw/preprocessed cameras, temporal batches, targets, and geometry checks.
2. [Model and training](notebooks/02_demo_bevformer.ipynb): model walkthrough,
   training with `BEVFormerTrainer`, logs, checkpoint resume, and validation.

Both notebooks declare parameters directly in their cells and use the 180/20
scene split. [BEVFormer_training.yaml](configs/BEVFormer_training.yaml) is reserved
for future script/job runs, including tmux; CLI YAML integration is pending.

## Command-line tools

Create a reproducible scene manifest:

```bash
PYTHONPATH=. python scripts/build_nuscenes_manifest.py \
    --dataroot data --output configs/bevformer_lite_180train_20val/scenes.json \
    --subset-size 200 --validation-fraction 0.1 --seed 42
```

Preview data preparation and image features:

```bash
PYTHONPATH=. python scripts/train.py \
    --dataroot data --manifest configs/bevformer_lite_180train_20val/scenes.json
```

Despite its name, `scripts/train.py` currently stops at data/image-feature
preparation. Use the training notebook for the full trainer workflow.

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
returned figure. BEV plots use square, equal-scale metric axes.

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
