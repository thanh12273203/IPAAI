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

The training notebook and YAML now select a larger experiment: **ImageNet
ResNet50, width 256, three encoder layers, six decoder layers**, and two hidden
layers per prediction branch. The 100×100 BEV and 300 queries remain unchanged.
Start with physical batch 1 / accumulation 8; GPU fit has not been measured for
this preset. Six epochs give 5,412 planned updates on the current manifest.
AdamW uses a 0.1 backbone LR multiplier, 500-update linear warmup, then cosine
decay. Explicit `backbone_weights='IMAGENET1K_V1'` downloads official PyTorch
weights into `logs/pretrained`, recording the identifier and SHA256.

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
velocity and attributes are not predicted. Training currently uses one process.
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
python -m scripts.download_nuscenes --urls-file data/nuscenes_urls.txt --remove-archives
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
python -m scripts.download_nuscenes --verify-only --dataroot data
```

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
