# BEVFormer-Lite

A repository-owned BEVFormer-style research baseline, not an exact reproduction
of the published model. Dataset and model implementation are in progress.

## Build the scene manifest

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH='.'
python scripts/build_nuscenes_manifest.py --dataroot C:\datasets\nuscenes --output data\manifests\bevformer.json --subset-size 200 --validation-fraction 0.1 --seed 42
```

Requires `nuscenes-devkit` and `<dataroot>/v1.0-trainval/scene.json`. The command
resolves official training names from the devkit against scene metadata and
requires all official training scenes to be present. Official validation scenes
are excluded from selection. Mini and test releases are not supported here.

The JSON stores selected scenes, `train_scenes`, and `validation_scenes` together
with their names/tokens, dataset version, seed, subset size, and validation
fraction. Model validation is drawn from the selected training subset. The
validation count uses Python `round`, bounded to keep both partitions non-empty:
the defaults select 200 scenes, with 180 for training and 20 for model validation.
Input scene order does not affect the result. Existing output files are preserved
unless `--overwrite` is passed.

This operation checks scene metadata only; sensor paths and sample-chain
completeness are checked when constructing the dataset below.

## Load keyframes and temporal history

```python
from src.utils.data import NuScenesDataset

dataset = NuScenesDataset(
    dataroot='data',
    manifest='data/manifests/bevformer.json',
    split='train',  # 'validation' selects the model-validation partition
    history_frames=3,
)
sample = dataset[0]
```

Construction checks manifest scene identities, complete chronological sample
chains, six keyframe camera paths and each keyframe's `LIDAR_TOP` path. Large JSON
tables are read incrementally, retaining records for the selected partition.
Startup scans metadata and checks paths; image decoding occurs on access. Sensor
`sample_data.prev/next` links are never followed, so absent non-keyframe sweeps do
not affect loading. Files must be within the dataset root. The dataset also
checks image dimensions against metadata when decoding.

Samples follow this contract (no batch dimension yet):

| Field | Representation |
| --- | --- |
| `images` | RGB `uint8` `[T, 6, 3, H, W]`, native resolution, no normalization |
| `camera_intrinsics` | FP32 `[T, 6, 3, 3]`, original image intrinsics |
| `camera_extrinsics` | FP32 translation `[T, 6, 3]` and `rotation_wxyz` `[T, 6, 4]`, camera sensor → capture-time ego |
| `camera_ego_poses` | Same dictionary shapes, camera capture-time ego → global |
| `ego_poses` | FP32 translation `[T, 3]` and `rotation_wxyz` `[T, 4]`, LiDAR-time reference ego → global |
| `history_valid_mask` | Boolean `[T - 1]`, excluding the always-valid current frame |
| `targets` | Current global centers `[N, 3]`, native sizes `[N, 3]` in width/length/height order, global wxyz rotations `[N, 4]`, integer labels `[N]`, annotation tokens |
| `lidar_path`, `lidar_token`, `lidar_extrinsics` | Current auxiliary LiDAR metadata; extrinsics map LiDAR sensor → its capture-time ego |

`T = history_frames + 1`, with `history_frames` configurable from 0 to 3. Samples
are ordered by scene name and then chronologically. History stays in the same
scene and uses annotated sample links. Early samples repeat their earliest real
frame on the left and mark those history slots False; future temporal code must
skip them. `frame_sample_tokens` includes these repetitions, and the current
frame is always last. Images across all cameras and timestamps must share a size.

The fixed camera order is front, front-right, back-right, back, back-left,
front-left (`CAMERA_CHANNELS`). Metadata also includes sample/scene tokens,
camera paths, camera sample-data tokens, sample timestamps, camera timestamps,
and LiDAR reference timestamps, all timestamps in nuScenes microseconds. Camera
views belong to the same annotated sample but retain their individual capture
times and poses; they are not assumed to have identical timestamps.

`DETECTION_CLASSES` records the label order: car, truck, construction_vehicle,
bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone. The local
category mapping follows the devkit's detection mapping. Other categories are
excluded; empty detection targets are supported. No point-count or range filter
is applied yet. Boxes retain global coordinates and full quaternions; ego-frame
target conversion, yaw/box encoding, and velocity estimation are subsequent
implementation stages. Optional resize/normalization and standalone geometry
utilities are available below. LiDAR contents are not loaded into model
inputs. A custom temporal/detection collator is still needed for batching.

## Image preprocessing and geometry

The default dataset output remains native RGB uint8. Enable deterministic
preprocessing explicitly:

```python
from src.utils.data import ImagePreprocessor, NuScenesDataset

preprocess = ImagePreprocessor(
    output_size=(450, 800),
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)
dataset = NuScenesDataset(
    'data', 'data/manifests/bevformer.json', image_transform=preprocess,
)
sample = dataset[3]
```

Preprocessing runs per real frame before temporal stacking, preserving the six
camera positions and padded-history mask. It converts RGB to [0, 1], resizes
with antialiased bilinear interpolation (`align_corners=False`), and normalizes
in FP32. The example produces FP32 `[T, 6, 3, 450, 800]` images. There is no
random augmentation. The default resize preserves the native 900 x 1600 aspect
ratio; other sizes are explicit resizes without cropping or letterboxing.
Intrinsic rows 0 and 1 scale by the exact width and height ratios, including
skew and principal point, with no half-pixel principal-point correction. These
normalization statistics do not imply ImageNet backbone initialization. Future
run metadata must record resolution, mean/std, and interpolation policy.

Geometry functions in `src/utils/geometry/` use FP32, including inside autocast:

- `frames.py`: unit wxyz quaternion conversion, pose matrices, rigid inverses,
  point transforms, relative poses, and the full reference-ego-to-camera
  transform chain. Relative poses subtract global translations before rotating
  to reduce FP32 cancellation when global coordinates are large.
- `bev.py`: ego metric xy ↔ fractional BEV column/row indices, cell centres,
  backward warp grids, and differentiable historical BEV resampling.
- `projection.py`: configurable pillar heights, camera projection, positive-depth
  and image-bound masks, per-query hit-camera masks, and sampling coordinates.

Matrices map source column vectors into target frames. Point arrays store xyz
on their last axis. Camera calibration maps sensor → capture-time ego, camera
poses map capture-time ego → global, and reference poses map LiDAR-time ego →
global. Compose these explicitly so camera capture-time motion is retained:

```python
from src.utils.geometry import (
    bev_reference_points, camera_from_reference_ego,
    pose_to_matrix, project_ego_points,
)

camera_from_ego = camera_from_reference_ego(
    pose_to_matrix(**sample['camera_extrinsics']),
    pose_to_matrix(**sample['camera_ego_poses']),
    pose_to_matrix(**sample['ego_poses']),
)
projection = project_ego_points(
    bev_reference_points(), camera_from_ego, sample['camera_intrinsics'],
    image_size=tuple(sample['images'].shape[-2:]),
)
# pixels/grid: [T, 6, 10000, 4, 2]; valid_mask: [T, 6, 10000, 4]
# hit_mask: [T, 6, 10000], True when any pillar height hits that camera.
```

BEV columns increase with ego x and rows with ego y. Flattened queries use
row-major order. The default metric edges are `(xmin, ymin, xmax, ymax) =
(-51.2, -51.2, 51.2, 51.2)`, with 1.024 m cells at 100 x 100. Four height-bin
centres span the default [-5, 3] m interval: -4, -2, 0, 2 m. These are local,
configurable geometry choices for this Lite baseline.

Image sampling coordinates use `2 * (pixel + 0.5) / (width, height) - 1` for
`grid_sample(..., align_corners=False)`. Validity requires positive depth above
the configured epsilon and `0 <= u < width`, `0 <= v < height`; this does not
test occlusion. Invalid grids have sentinel value 2 and invalid pixels are
zeroed. Always use `valid_mask` during aggregation; a sentinel alone is not an
aggregation mask.

`warp_previous_bev` takes `[B, C, H, W]` features and previous/current
ego-to-global `[B, 4, 4]` poses. It maps current z=0 cell centres into previous
ego, then samples previous xy with bilinear interpolation and zero padding.
This is a planar approximation when poses include pitch/roll or height changes.
Sampling uses FP32 for portability and returns the input feature dtype, retaining
gradients. No temporal attention, history detachment, or scene state is managed
by this primitive.

`src/utils/viz/geometry.py` provides `plot_camera_reference_points` and
`plot_bev_alignment`. They return Matplotlib figures without saving or displaying
them. Undo image normalization before camera plotting (or supply uint8 RGB),
and pass projected pixels plus their validity mask. BEV plots show channel-L2
feature magnitudes on metric axes. Metric BEV and camera box diagnostics are
available alongside target preparation (see below).

In Bash/WSL, run all tests in the project environment:

```bash
source venv/bin/activate
PYTHONPATH=. python -m pytest tests -q
```

The unit-test modules use synthetic inputs for controlled edge cases.
`tests/test_nuscenes_integration.py` additionally reads installed nuScenes data.
It selects one official training scene deterministically (seed 42), indexes it
once, and loads two target samples: its first keyframe and its fourth keyframe
with three earlier frames. No production manifest or sensor files are changed.

The integration checks cover the real 180/20 manifest split, six-camera loading,
history masks, annotations, resized RGB values against Pillow, intrinsic scaling,
and camera projection against the official devkit's transform/projection helpers.
Projection comparisons allow 0.1 pixel for quantization of raw global poses to
FP32; visibility comparisons exclude points within that margin of image edges.
BEV warping uses real ego poses and synthetic coordinate features as probes;
there are no trained model features or detection-quality assertions yet. This
small sample check does not establish correctness across the entire release.

Real-data tests run automatically when `data/v1.0-trainval` is installed. On a
machine without the dataset, they report skips with a reason. Set
`NUSCENES_DATAROOT` to use another installation or require real-data execution:
an explicitly configured missing path, partial installation, or required missing
keyframe file fails instead of silently skipping.

```bash
source venv/bin/activate
# Real-data checks only, requiring this installation:
NUSCENES_DATAROOT=data PYTHONPATH=. python -m pytest tests -m integration -q
# Fast synthetic checks only:
PYTHONPATH=. python -m pytest tests -m 'not integration' -q
```

Run the tests with:

```powershell
$env:PYTHONPATH='.'
pytest tests/test_nuscenes_splits.py tests/test_nuscenes_dataset.py tests/test_trainer.py -q
```

### Model-ready data batches

`DataConfig` records preprocessing, loader settings, the saved scene manifest
path, and the target encoding. Loading uses installed keyframe files; it does
not acquire data or silently create a new split. Keep the manifest itself with
the saved configuration for reproducibility. From a notebook (or inside a
script's `if __name__ == '__main__':` guard when using worker processes):

```python
from src.configs import DataConfig
from src.utils.data import build_nuscenes_dataloader, move_batch_to_device

config = DataConfig(manifest_path='data/manifests/bevformer.json')
config.save('data_config.json')
train_loader = build_nuscenes_dataloader(config, split='train')
validation_loader = build_nuscenes_dataloader(config, split='validation')
batch = move_batch_to_device(next(iter(train_loader)), 'cpu')
```

The default CPU batch contains normalized FP32 images `[B,4,6,3,450,800]`,
rescaled intrinsics, capture-time `camera_from_ego` matrices, reference
`ego_to_global` matrices, history masks, and a list of current-frame targets.
`previous_from_current[:, t]` maps current reference-ego coordinates into the
previous frame, for BEV sampling. Use it only where `previous_valid_mask` is
true. `frame_valid_mask` includes the current frame; `history_valid_mask` does
not. Invalid left padding must not update recurrent state. Camera/scene/sample
tokens, paths, timestamps, and auxiliary LiDAR calibration are retained; LiDAR
is not a camera-model input. Device transfer preserves tensor dtypes and leaves
non-tensor metadata intact. Use autocast around the future model, not `.half()`
on the batch. Train loading shuffles reproducibly from the configured seed;
validation preserves scene chronology. Workers default to zero, pinning off.

Targets use **current LiDAR-reference ego coordinates**. `boxes` are
`[x,y,z,width,length,height,yaw]`, with length along box-local x and width along
box-local y. `encoded_boxes` use normalized xyz (configured six-bound range),
log dimensions in meters, then sin/cos yaw: eight values per box. The encoding
identifier is `ego_xyz_logwlh_sincos_v1`; `decode_boxes` provides its inverse.
Centers outside the half-open configured xyz range are filtered, retaining a
`selection_mask` over the original supported-category annotations. Empty targets
are valid and objects are never padded. The default z bounds are -5 to 3 meters;
this center filter is an explicit baseline choice to revisit with model results.
Velocity and sensor-point-count filtering are not implemented in this step.
`rotations_ego` preserves full annotation pitch/roll for diagnostics; training
boxes deliberately approximate orientation by yaw only. Future head, matching,
loss, and decoder implementations must use this same encoding and class order.

`plot_bev_boxes` and `plot_camera_boxes` in `src.utils.viz` accept metric boxes;
pass target `rotations_ego` for full-orientation ground-truth diagnostics. Camera
plots require uint8 RGB or floats in [0,1]; undo normalization with configured
mean/std before displaying batch images. They clip edges against the near plane
and image boundary, including boxes whose corners lie outside the view. All
plots return figures without writing files; callers close figures when done.

`tests/test_batching.py` checks controlled batch/target/projection edge cases.
Real-data tests additionally compare a batch of the first and fourth keyframes
against independent devkit boxes, and exercise a saved configuration through the
loader at a reduced test resolution. These establish data preparation, not model
training or detection accuracy. Model, criterion, BEVFormer trainer, and detection
evaluation remain the next implementation stages.

### Run the preparation entry point

`scripts/train.py` now runs from installed, unmodified nuScenes keyframe images
and metadata through scene selection, preprocessing, target preparation, loader
construction, and a model-ready batch. Download and extract the licensed dataset
first; this entry point does not download nuScenes or start model training.

For a small real-data walkthrough from the repository root:

```bash
source venv/bin/activate
PYTHONPATH=. python scripts/train.py --dataroot data --subset-size 2 --validation-fraction 0.5
```

Omit the subset flags to select the baseline 180 training / 20 model-validation
scenes. Pass `--manifest path/to/manifest.json` to reuse an existing selection;
its stored split and seed take precedence over scene-selection flags. A separate
loader seed controls training shuffle. Each invocation creates a new timestamped
folder under `outputs/data_preparation/` containing the manifest snapshot, data
configuration, batch summary, and five PNGs:

- `01_raw.png`: the six native-resolution RGB cameras for one current keyframe.
- `02_preprocessed.png`: the same cameras after resizing, with normalized tensor
  statistics. Normalization is reversed only for display.
- `03_temporal_inputs.png`: all six views across history and current time, with
  invalid left padding explicitly marked.
- `03_camera_targets.png`: retained current-frame ground-truth boxes projected
  with resized intrinsics and capture-time camera poses.
- `03_bev_targets.png`: current-ego ground truth and target/batch contract details.

`--example-index` selects the same keyframe for every preview (default 3, normally
with three earlier frames). The separately prepared shuffled training batch uses
`--batch-size`; the summary records both preview and batch tokens. Use `--device
cuda` to transfer that batch to an available GPU. CPU is the default. Input size,
history length, workers, output root, and seed also have CLI options.

The visualization block in `scripts/train.py` is marked for easy commenting out;
`--no-visualizations` disables it without edits. Notebook-facing functions live in
`src/utils/viz/example.py` and return figures without saving files. The script
stops with `train_loader`, `validation_loader`, and `batch` available inside
`main`; model, loss, and trainer integration can follow at the marked location.

### Shared image backbone and FPN

The image feature stage now lives entirely in `src/models/`:
`resnet.py` implements ResNet18 locally, `fpn.py` provides the feature pyramid,
and `image_encoder.py` shares both across the six cameras. `ImageEncoder`
accepts one temporal frame, shaped `[B, 6, 3, H, W]`; it intentionally leaves
historical/current-frame gradient control to the future temporal trainer.

The backbone exposes C4 (256 channels, stride 16) and C5 (512 channels, stride
32). The FPN projects both to `model_dim`, fuses C5 into C4 with nearest-neighbor
upsampling to the exact C4 size, and applies separate 3×3 output convolutions.
P6 comes from a learned 3×3 stride-two convolution on P5. This explicit two-input
FPN variant is a local BEVFormer-Lite choice, not an exact published BEVFormer
configuration. At 450×800 and width 128 the three outputs are:

```text
[B, 6, 128, 29, 50]
[B, 6, 128, 15, 25]
[B, 6, 128,  8, 13]
```

`ModelConfig` records width, the FPN variant, the backbone checkpoint selection,
and the BatchNorm policy. Scratch initialization is the default. BatchNorm uses
batch statistics during training unless `freeze_batch_norm=True`, which fixes
running statistics while leaving affine parameters trainable. A shared backbone
sees all six views as batch items. The preview uses eval/inference mode; its
outputs must be recomputed with gradients for actual training.

`--backbone-checkpoint /path/to/resnet18.pth` explicitly loads local backbone
weights. Accepted files contain either a plain state dictionary or `state_dict`;
standard torchvision ResNet18 keys are supported, with only the classifier
`fc.weight`/`fc.bias` omitted. Other mismatches fail. No weights are downloaded.
The run records the resolved checkpoint path and SHA256; the FPN is always
scratch-initialized. Record where externally pretrained checkpoints came from
with the experiment; a checkpoint hash alone does not establish its training
source. Default image normalization remains the configured ImageNet RGB mean/std.

`scripts/train.py` now also saves `model_config.json`, `feature_summary.json`,
and `04_image_features.png`. The feature figure uses the same current keyframe
as the preceding previews and displays channel-RMS magnitudes with one color
scale per pyramid level across all cameras. Scratch activations are **untrained**;
these heatmaps are neither object predictions nor attention weights.

```bash
source venv/bin/activate
PYTHONPATH=. python scripts/train.py --subset-size 2 --validation-fraction 0.5
# CUDA feature preview with recorded peak memory and precision:
PYTHONPATH=. python scripts/train.py --subset-size 2 --validation-fraction 0.5 --device cuda --precision fp16
```

Use `--model-dim 256` for the wider variant, `--freeze-batch-norm` when appropriate,
and `--no-visualizations` to skip all preview figures. Preview precision defaults
to FP32; CUDA FP16 and BF16 are explicit options. Calibration and targets remain
FP32. The feature summary records output shapes/dtypes, initialization provenance,
precision, PyTorch version, and CUDA allocated/reserved peak memory when available.

Tests compare the local backbone with torchvision under identical weights,
verify camera ordering and gradient flow, and run real six-camera nuScenes
inputs at the default resolution. The CUDA integration test compares FP32,
FP16, and supported BF16 forwards, checks FP32 calibration invariance, and runs
backward/optimizer smoke steps using a feature-energy proxy. That proxy is not
a detection loss, and its memory measurements cover only this feature stage.
Spatial/temporal BEV attention is available as standalone modules below. The
the BEVFormer trainer remains to be implemented. Matching and losses are described below.
The image-to-BEV model is available below.

### Multi-scale deformable attention primitive

`src/models/deformable_attention.py` implements the aggregation described in
[Deformable DETR, equation (3)](https://arxiv.org/abs/2010.04159). Sampling and
initialization conventions were checked against the
[official implementation](https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/ops/modules/ms_deform_attn.py)
and its
[PyTorch sampling reference](https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/ops/functions/ms_deform_attn_func.py).
The local implementation uses standard PyTorch throughout, with no compiled
extension or runtime dependency on the reference repository.

`MultiScaleDeformableAttention` predicts offsets and attention logits from the
query, projects values, samples around reference locations, combines heads,
and projects the result. Defaults are width 128, eight heads, three levels,
four points per level/head, and chunks of 512 queries. Queries are `[B, Q, C]`,
feature levels are `[B, C, H_level, W_level]`, and output is `[B, Q, C]`.
Reference points are `[B, Q, L, 2]` normalized xy; reference boxes may instead
be `[B, Q, L, 4]` normalized xywh. References and query positions are supplied
by the caller, not inferred inside this module.

```python
from src.models import MultiScaleDeformableAttention

attention = MultiScaleDeformableAttention(
    model_dim=128,
    num_heads=8,
    num_levels=3,
    num_points=4,
    query_chunk_size=512
)
# query, references, feature_levels, and visibility are caller-provided tensors.
update = attention(
    query=query,
    reference_points=references,
    features=feature_levels,
    reference_valid_mask=visibility
)
```

Coordinates are normalized against each entire feature map, including padding.
Feature pixel `(x, y)` has center `[(x + 0.5) / W, (y + 0.5) / H]`; the sampler
converts these coordinates to `[-1, 1]` for `grid_sample(align_corners=False)`.
Point offsets are in feature pixels and divided by `[W, H]`; box offsets are
multiplied by half the box wh and divided by the number of points. Initial
head directions are radial with progressively increasing sampling radii.
Initial attention is uniform over levels and points for each head.

Two explicit mask types extend the reference interface:

- `reference_valid_mask`: Boolean `[B, Q, L]`, True for valid references.
  When omitted, normalized-center bounds `[0, 1]` determine validity. When
  supplied, the mask is authoritative, allowing the caller to preserve actual
  camera visibility at half-pixel-adjusted image boundaries. Attention
  renormalizes across valid levels/points; all-invalid queries produce exactly
  zero, even after output-projection bias. Box sizes must remain positive and
  every input finite, including masked entries.
- `feature_valid_masks`: one Boolean `[B, H_level, W_level]` tensor per level,
  True for valid values. Invalid pixels become zero after projection so the
  value bias cannot leak into padding. Displaced samples outside the feature
  map use bilinear zero padding, without attention renormalization or clamping.

Geometry projection currently returns `[-1, 1]` grids; use `(grid + 1) / 2`
with its visibility mask to pass them here. The supplied mask preserves
visibility for camera pixels beyond the final pixel center that map slightly
above 1 under this conversion; bilinear sampling uses zero padding at the
boundary. Do not infer camera visibility solely from feature sampling bounds.

`multi_scale_deformable_sample` exposes the numerical core separately for
explicit projected values `[B, M, D, H_level, W_level]`, sampling locations
`[B, Q, M, L, P, 2]`, and weights `[B, Q, M, L, P]`. It performs neither
projections nor masking/softmax and returns FP32 `[B, Q, M * D]`.

Offset/logit projections, coordinates, feature sampling, and accumulation run
in FP32 under autocast; value/output projections may use the selected AMP dtype.
Chunking bounds the per-chunk offsets, logits, and sampled feature buffers.
Projected values are prepared once and reused. Training still retains backward
activations for all chunks; this is not a guarantee of constant total memory.
Set `query_chunk_size=None` to compare against unchunked execution.

Tests check an independent scalar bilinear oracle and its gradients, boundary
padding, point/box offset units, masks, empty queries, radial initialization,
chunked outputs and gradients, and CUDA FP16/BF16 backward execution. A real-data
test feeds the current image encoder's features and calibrated BEV projections
through attention, treating cameras as independent batch entries.

This module supplies the sampling primitive first. It does not add residuals,
normalization, dropout, camera aggregation, pillar-height aggregation, positional
embeddings, or recurrent BEV state. `scripts/train.py` continues to stop after
the image feature stage; the full image-to-BEV model is exposed separately below.

### Spatial and temporal BEV attention

`src/models/spatial_cross_attention.py` and
`src/models/temporal_self_attention.py` implement local PyTorch attention using
the deformable sampling primitive. Their roles follow
[BEVFormer](https://arxiv.org/abs/2203.17270), with explicit Lite aggregation
choices recorded in `ModelConfig`:

- `sca_variant='cyclic_height_points_camera_mean'`: project four ego-frame
  pillar heights into calibrated cameras and gather visible queries. Each scale
  uses eight total points per head, assigned to heights by `point % 4`, with
  initial radii 1 through 8. Attention normalizes across scales and points and
  camera updates are averaged. Invalid heights are zeroed after softmax without
  redistributing their weights; entirely invisible queries return zero. This
  explicit mask remains a deliberate difference from the reference.
- `tsa_variant='aligned_history_current_separate_softmax_mean'`: warp the previous
  BEV into the current ego frame, condition offsets and weights on concatenated
  aligned history and positioned current queries directly at width `2C`.
  Normalize sampling weights separately per temporal source, average the two
  aggregates, then apply the shared output projection. Positions never enter
  sampled values. Historical centers outside the old grid are excluded;
  missing history uses the current query map. Historical features are detached
  by default through `detach_history=True`.

Both modules accept queries `[B, H_bev * W_bev, C]`. SCA additionally accepts
image features `List[Tensor]` with each level `[B, N_camera, C, H_level, W_level]`,
camera-from-ego transforms `[B, N_camera, 4, 4]`, intrinsics
`[B, N_camera, 3, 3]`, and resized image dimensions `(height, width)`. It returns
an update with the query shape. TSA accepts historical BEV `[B, C, H_bev, W_bev]`
and previous/current ego-to-global poses `[B, 4, 4]`; it returns the update and
the aligned context map. Its optional Boolean `history_valid_mask` is `[B]`;
callers must clear it at scene boundaries or omit history entirely.

```python
from src.configs import ModelConfig
from src.models import SpatialCrossAttention, TemporalSelfAttention

config = ModelConfig()
sca = SpatialCrossAttention.from_config(config)
tsa = TemporalSelfAttention.from_config(config)
# Supply current queries and place modules/tensors on the same device.
temporal_update, aligned_context = tsa(query=query)  # First frame, no history.
spatial_update = sca(
    query=query + temporal_update,
    features=feature_levels,
    camera_from_ego=camera_from_ego,
    camera_intrinsics=camera_intrinsics,
    image_size=(450, 800)
)
```

This illustrates the standalone interfaces, not a complete encoder layer.
Residual connections, normalization, positional embeddings, and the feed-forward
block are implemented by `BEVEncoder`; recurrent execution remains caller-owned. TSA stores no
hidden temporal state. Construct historical BEV under `torch.no_grad()` in the
future training loop as well as keeping the default detachment policy.

Defaults are a `100 x 100` BEV grid, width 128, eight heads, four temporal sampling
points per source/head, eight spatial points per scale/head, three image scales, four pillar heights, and chunks of
512 queries. Geometry and sampling remain FP32 under autocast. SCA projects each feature scale once per camera; heights no longer duplicate
feature levels. The primitive also caches repeated feature/mask objects within
a single forward. Chunking reduces temporary
buffers but does not eliminate retained backward activations.

Tests cover camera visibility and permutation, height masks, camera averaging,
chunked outputs/gradients, translation/yaw alignment, missing and reset history,
and history detachment. Real nuScenes samples exercise the complete image
feature-to-attention path. A CUDA test checks the default 10,000-query grid,
FP32/FP16 agreement, finite gradients, and peak memory. Its backward loss is a
feature-energy proxy; it does not measure full detection training memory.


### Image-to-BEV model

`src/models/bevformer.py` contains both `BEVEncoder` and `BEVFormer`.
The encoder starts from learned BEV queries and adds learned row-plus-column
positions to attention queries (`position_variant='learned_row_column_sum'`).
Each independently parameterized layer performs TSA, residual + LayerNorm,
SCA, residual + LayerNorm, then a two-linear-layer ReLU feed-forward network
and residual + LayerNorm. Defaults are `num_encoder_layers=1`, `ffn_dim=512`,
and `encoder_dropout=0.1`. Dropout applies to residual updates and the hidden
feed-forward activation. These settings are persisted by `ModelConfig`.
Every layer attends to the same incoming previous-frame state.

`BEVFormer` combines the shared ResNet18/FPN with this encoder. Its current
output dictionary contains `bev_features` and `aligned_previous_bev`; the
second return value is the same current BEV tensor as `bev_features`, shaped
`[B, C, H_bev, W_bev]`. Detection predictions are included unless
`only_bev=True`. Aligned context
falls back to unpositioned current queries when history is missing, so callers
must use their history-validity mask when interpreting that diagnostic.

```python
from src.models import BEVFormer

model = BEVFormer(config).to(device)
outputs, current_bev = model(
    images=batch['images'][:, -1],
    camera_from_ego=batch['camera_from_ego'][:, -1],
    camera_intrinsics=batch['camera_intrinsics'][:, -1],
    previous_bev=previous_bev,
    previous_ego_to_global=batch['ego_to_global'][:, -2],
    current_ego_to_global=batch['ego_to_global'][:, -1],
    history_valid_mask=batch['previous_valid_mask'][:, -1]
)
```

Start with `previous_bev=None` and no valid history. Build earlier states in
chronological order under `torch.no_grad()`, carrying their ego poses alongside
them, then execute the current frame with gradients enabled. Clear state or
set the per-item history mask to False at scene boundaries. The model does not
store hidden state or select training/evaluation mode. In particular, `no_grad`
does not disable BatchNorm statistic updates; the future trainer must select
its historical evaluation policy explicitly. Default TSA detachment prevents
accidental gradients into an incoming historical state.

Unit tests check layer order, multiple encoder layers, scene resets, learned
query/position gradients, image/backbone gradients, and configuration/state
roundtrips. Real-sample tests recur through three historical frames and one
current frame. The CUDA case uses the default grid and width, compares FP16
with FP32, and checks backward gradients through the backbone, FPN, and encoder.
The recurrent detector test now uses Hungarian assignment and supervised
focal/L1 losses against real targets, including intermediate decoder layers.
`scripts/train.py` still provides the existing data/image preview; training-loop
integration remains future work.


TSA fidelity corrections use separate per-source softmax and a fixed two-source
mean, direct `2C` offset/logit predictors, and a separate `query_pos` input.
BEVEncoder supplies positions only for prediction; sampled current values remain
unpositioned content. Missing history duplicates current content. A masked
out-of-range historical source contributes zero but retains its half of the
fixed mean; its weight is not reassigned to the current source.
The deformable primitive defaults to its unchanged joint multi-scale softmax;
TSA explicitly selects `level_normalization='separate_mean'` and `query_dim=2C`.
These corrections change TSA checkpoint shapes and remove the old conditioning
projection. Old TSA checkpoints are not directly compatible, and configurations
explicitly naming the old joint-softmax variant are rejected. The subsequent spatial sampling and embedding update is described below.


Spatial sampling now follows the reference's total-point contract:
`num_spatial_sampling_points=8` is the total **per scale and head**, not per
height. It must be divisible by `num_reference_heights=4`; point order cycles
through the four heights twice. `num_sampling_points=4` continues to configure
TSA only. The deformable primitive accepts per-point references without
repeating the feature levels. Tests verify the resulting sampled coordinates
against an independent coordinate-ramp calculation. Unlike the reference,
invalid-height samples are explicitly zeroed; pillar bin centers, pixel-center
normalization, and pose-based full-grid temporal warping remain Lite choices.

Embedding settings are persisted and independently configurable:

| Setting | Default | Behavior |
| --- | --- | --- |
| `use_camera_embeddings` | `True` | Learned six-camera identity added to FPN values in dataset camera order |
| `use_level_embeddings` | `True` | Learned scale identity added to each of the three FPN levels |
| `use_can_bus_embedding` | `False` | Optional 18-input motion MLP added to initial BEV queries |

Camera/level embeddings are applied once before the encoder layers, without
modifying the caller's features. The motion MLP uses two linear layers, ReLU
activations, and LayerNorm. Enabling it requires `can_bus` shaped `[B, 18]`
in both `BEVFormer.forward` and `BEVEncoder.forward`; missing or invalid inputs
raise an error. Supplying signals while the option is disabled also raises.
The dataset currently does not load CAN-bus signals, so the default is an
explicit motion-conditioning ablation. Geometric pose alignment remains active.
The caller must prepare/reset motion deltas consistently with the
[reference dataset](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/datasets/nuscenes_dataset.py)
and [converter](https://github.com/fundamentalvision/BEVFormer/blob/master/tools/data_converter/nuscenes_converter.py).
Camera embeddings follow this repository's `CAMERA_CHANNELS` order, which differs
from the official converter; external weights require explicit reordering.

Old SCA checkpoints have different predictor shapes/layouts and lack the new
camera/level parameters. They are not directly compatible. Configurations naming
the previous SCA variant are rejected rather than silently reinterpreted.


### Compact detection head and box decoding

`src/models/detection_head.py` implements `DetectionHead`. Defaults are 300
object queries, three decoder layers, eight heads, four deformable samples per
head on the single BEV feature level, feed-forward width 512, and dropout 0.1.
These are independently configurable through `ModelConfig`. The variant is
recorded as `detection_variant='deformable_xy_iterative_xyz_v1'`.

Learned query positions and content initialize each frame's decoder. Each layer
performs query self-attention, deformable cross-attention at normalized xy
references, and a ReLU feed-forward block, with residuals and LayerNorm.
A learned projection initializes normalized xyz references. Each layer refines
xyz in inverse-sigmoid space and detaches the new references before the next
layer, while retaining the feature graph. The final regression layer starts at
zero weights with a unit cosine bias: initial dimensions are one meter and yaw
is zero. Classification biases start at a 0.01 foreground prior. These are
initialization choices, not trained predictions.

Outputs include:

| Key | Shape | Meaning |
| --- | --- | --- |
| `class_logits` | `[B, Q, 10]` | Final sigmoid-class logits, no background channel |
| `box_predictions` | `[B, Q, 8]` | Final target-v1 encoded boxes in FP32 |
| `all_class_logits` | `[L, B, Q, 10]` | Per-layer predictions for auxiliary losses |
| `all_box_predictions` | `[L, B, Q, 8]` | Per-layer box predictions for auxiliary losses |
| `object_features` | `[B, Q, C]` | Final object-query features |

The box order exactly matches the existing target encoder: normalized xyz,
log width/length/height in meters, sine yaw, cosine yaw. Metric decoding produces
current-ego xyz/wlh/yaw. This explicit v1 layout differs from the official
head's box ordering and omits velocity. XY center bounds come from `bev_range`;
Z bounds use `box_z_range=(-5, 3)`, separately from pillar sampling heights.
Call `model_config.validate_data_config(data_config)` before training to reject
mismatched center bounds or encoding identifiers.

```python
model_config.validate_data_config(data_config)
model = BEVFormer(model_config).to(device)
# Normal model calls now include detection outputs; use only_bev=True on history.
outputs, current_bev = model(
    images=batch['images'][:, -1],
    camera_from_ego=batch['camera_from_ego'][:, -1],
    camera_intrinsics=batch['camera_intrinsics'][:, -1]
)
detections = model.detection_head.decode(outputs)
```

`decode` applies sigmoid scores and global top-k query/class selection per
frame, then the configured score threshold. Defaults are 300 detections and a
0.1 threshold. A query may appear with multiple class labels. There is no NMS.
Each result includes metric `boxes`, `scores`, `labels`, and `query_indices`;
empty results retain their shapes. Decoding runs in FP32 without gradients and
rejects non-finite boxes, overflowed dimensions, and undefined zero-vector yaw.
Global nuScenes result conversion, velocity, and the training loop remain
future work. Matching and supervised losses are implemented below. The model has randomly initialized predictions until then.

`BEVFormer` preserves its `(outputs, current_bev)` return contract and diagnostic
BEV fields. `only_bev=True` skips the head for historical calls under `no_grad`.
Old encoder-only checkpoints need an explicitly initialized detection head;
strict loading as a full detector now reports missing head parameters.
Tests cover metric decoding, score selection and empty results, iterative
refinement/detachment, auxiliary gradients, and model/data convention mismatch.
Real-sample CPU/CUDA tests recur through three historical frames, compare FP32
and FP16 current predictions, and backpropagate supervised focal/L1 loss through
the full detector.
They establish numerical execution, not learned detection accuracy.


### Hungarian matching and supervised detection loss

`src/loss/hungarian_matcher.py` performs per-frame one-to-one assignment with
SciPy, using FP32 focal classification costs plus encoded-box L1 costs.
`src/loss/detection_loss.py` computes sigmoid focal classification for all
queries and L1 regression for matched boxes. Unmatched queries are all-negative
class targets. Empty-target frames still train classification and have a
zero box loss connected to the prediction graph. Targets must have valid class
indices, finite normalized centers, positive dimensions, and unit sin/cos yaw.

`LossConfig` separately persists classification/box **loss** weights and
classification/box **matching** weights. Both default to 2.0 and 0.25;
focal alpha/gamma are 0.25 and 2.0. Eight regression-code weights default to one.
Each intermediate decoder layer is independently matched and supervised, with
auxiliary weight 1.0. Components divide by the number of assigned positives,
clamped to one; distributed execution uses the mean positive count across ranks.
The returned `loss` is the sum of weighted `loss_cls`, `loss_bbox`, and each
`loss_cls_aux_i` / `loss_bbox_aux_i`. No velocity or IoU term is enabled.

```python
from src.configs import LossConfig
from src.loss import DetectionLoss

loss_config = LossConfig()
criterion = DetectionLoss(loss_config)
losses = criterion(outputs, batch['targets'])
losses['loss'].backward()  # Use GradScaler for CUDA FP16 training.
```

These choices follow section 3.5's L1 box supervision and the
[official training configuration](https://github.com/fundamentalvision/BEVFormer/blob/master/projects/configs/bevformer/bevformer_base.py).
Local normalized xyz/logwlh/sincos targets remain an explicit representation
change from the official encoding, so equal nominal loss weights do not imply
identical metric-center weighting. Section 4.1's mAP, NDS, and translation,
scale, orientation, velocity, and attribute errors are evaluation metrics, not
substitutes for differentiable training losses. Official nuScenes evaluation
and velocity/attribute output handling remain future work.

For clarity, the paper's section 4.2 `N_ref=4` means four **height references**
(`num_reference_heights` in configuration, `num_heights` in SCA). The paper text
separately describes four samples per height/head, while the official base
configuration/code uses eight total points per scale/head across four heights.
The current default follows the code: `num_spatial_sampling_points=8` gives two
per height. Setting it to 16 gives four per height without changing `N_ref`.
This paper/code difference is explicit; no SCA setting changes during loss work.

### nuScenes detection metrics

`src/utils/metrics.py` provides `NuScenesDetectionMetrics` for accumulating
prepared local boxes and `evaluate_nuscenes_detection` for full official
results-file evaluation. The implementation uses the installed official
nuScenes devkit's matching, interpolation, AP, and TP-error algorithms rather
than approximating them with training losses or box-IoU matching.

```python
from src.utils.metrics import NuScenesDetectionMetrics

metrics = NuScenesDetectionMetrics()
metrics.update(batch['sample_tokens'], detections, batch['targets'])
# Update across the entire validation set before computing.
summary = metrics.compute()
metrics.reset()
```

Prepared inputs are metric current-ego xyz/wlh/yaw boxes and class indices;
predictions also require sigmoid confidence scores. Predictions and targets
must share the same frame for each token. Matching uses score-ordered nearest
unmatched same-class ground truth, separately at 0.5, 1, 2, and 4 meters.
AP follows the devkit's 101-point interpolation and 0.1 minimum precision/recall.
TP errors use 2-meter matches: translation in meters, aligned-size `1 - IoU`,
yaw in radians, planar velocity error in meters/second, and attribute error.
Barrier yaw is periodic over pi; cone yaw and barrier/cone velocity/attributes
are excluded as in the devkit. All ten classes contribute to mAP; absent classes
have zero AP, so small-sample diagnostic mAP need not approach one even for
perfect predictions on the classes present.

Returned keys are `mAP`, `mATE`, `mASE`, `mAOE`, `mAVE`, `mAAE`, `NDS`,
`per_class`, `num_samples`, `protocol`, and the official evaluation `config`.
By default, `mAVE`, `mAAE`, and `NDS` are None because the current head/targets
lack velocity and attributes. Enable `evaluate_velocity=True` and/or
`evaluate_attributes=True` only when both predictions and targets contain
`velocities` `[N, 2]` and/or `attributes` lists. Enabled inputs are validated;
none are fabricated. NDS is available only with all five TP metrics, using
`(5 * mAP + sum(max(0, 1 - error))) / 10`.

The prepared-box API filters by official ego-distance class ranges and rejects
duplicate sample tokens, invalid boxes/scores/labels, and more than 500 predicted
boxes per sample. It accumulates across batches rather than averaging batch AP.
It does not infer zero-point annotations or bicycle-rack metadata from box
coordinates. Its `protocol` therefore identifies diagnostics, not official
leaderboard evaluation. The existing target center-range filtering is also a
local dataset choice. For evaluation, consider decoding with
`detection_score_threshold=0.0` to avoid discarding low-confidence predictions
before constructing precision/recall curves; the metric adds no score threshold.

For full dataset scoring, call `evaluate_nuscenes_detection(result_path,
dataroot, output_dir, version, eval_set)` with complete global-coordinate JSON
predictions for an official split. It delegates dataset filtering and metric
artifact generation to `NuScenesEval`, with plots disabled, and returns the
official summary (`mean_ap`, `tp_errors`, `nd_score`, etc.). Global result
conversion and velocity/attribute model outputs remain separate integration
work. The wrapper does not silently substitute a custom scene subset for an
official split.

### Fixed-sample supervised overfitting check

Run from the repository root with the environment activated:

```bash
source venv/bin/activate
OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/ipaai-mpl PYTHONPATH=. python scripts/overfit.py --device cuda --precision fp32 --steps 400
```

The diagnostic uses one real training keyframe by default (`--sample-indices 3`)
and supports one to four distinct indices. Each sample includes its three
historical keyframes. Historical BEV is rebuilt in evaluation mode under
`no_grad` before every optimizer update; current-frame predictions retain the
full image-to-detection graph. All model parameters are optimized with AdamW,
learning rate 0.0005, zero weight decay, and gradient clipping at norm 35.
No feature tensors or historical BEVs are cached across model updates.

This is a deliberately reduced memorization configuration: images `224 x 400`,
BEV `20 x 20`, width 64, one encoder layer, 100 object queries, and two decoder
layers. Dropout is disabled. The scratch backbone updates BatchNorm running
statistics on current frames; historical frames and diagnostics use evaluation
mode without updating those statistics. Freezing the uncalibrated scratch
statistics caused feature growth and FP16 overflow in the earlier diagnostic.
It preserves all six cameras,
full target range, temporal alignment, and supervised focal/L1 losses. It does
not establish full-resolution training quality or held-out generalization.
Start with FP32; `--precision fp16` enables CUDA autocast and GradScaler.

Each timestamped directory in `outputs/overfit/` contains the exact scene
manifest, data/model/loss configs, seed, sample tokens, run settings, per-update
loss/gradient logs, periodic FP32 validation, a resumable trainer checkpoint,
and `report.json`. The report points to the nested trainer run directory and
checkpoint; new runs use `updates.jsonl` and validation CSV/JSON rather than the
legacy `progress.jsonl` and `final.pt`. Before/after images compare
predictions with ground truth in BEV and show both on camera views. The saved
prediction tensors use normal decoder score selection, not ground-truth matches.
BEV box plots use fixed metric limits from the configured perception range,
with equal x/y scaling. The default `[-51.2, 51.2]` m range on both axes produces
a square plot rather than automatically cropping around the displayed boxes.

Acceptance checks are declared in `src/engine/overfit.py`: halve total loss and
mean matched xy error, reduce final-layer classification and box losses by at
least 30%, place at least half of Hungarian-matched boxes within 2 meters, reach
at least 90% matched class accuracy, and complete every requested optimizer
update. Matched localization/class statistics are diagnostics, not official
nuScenes recall or mAP. A failed run exits nonzero after saving its final report
and previews. Numerical exceptions fail immediately and retain existing logs.
The consolidated path uses the trainer's completed-window checkpoint/resume
interface. Earlier overfit runs retain their original artifact format.

The verified initial run used FP32, frozen BatchNorm, and one real sample with 13 targets. Over
400 updates, total loss fell from 5.624 to 0.0321 and mean matched xy error from
24.57 m to 0.725 m; 12/13 matched boxes were within 2 m and matched class
accuracy reached 100%. All acceptance checks passed. FP16 trials at learning
rates 0.002 and 0.0005 encountered non-finite forward activations during repeated
optimization with this scratch/frozen-BatchNorm diagnostic configuration.
The 0.0005 failure was reproduced at update 14: the first non-finite module was
SCA's deformable-attention value projection. Its FP16 input remained finite
(maximum absolute value 46,816), but the same model state evaluated in FP32
produced projected values up to 69,160, exceeding FP16's finite limit of 65,504.
FP32 loss at that state remained finite (2.4391). This was forward activation
overflow, not a non-finite loss or an optimizer-gradient failure.

The overfit script now uses `freeze_batch_norm=False`, matching the model's
existing scratch default. This changes the experiment's normalization policy,
which is saved in `model_config.json`; no attention architecture, geometry
precision, or projection clipping was added. Historical autocast disables its
weight cache and explicitly preserves the caller's FP16/BF16 dtype. Regression
tests verify that history has no gradients, the current frame reaches every
major model component, and only current frames update BatchNorm statistics.

With this correction, the same real sample, seed 42, learning rate 0.0005, and
400 FP16 updates passed all acceptance checks. Loss fell from 5.624 to 0.03982,
mean matched xy error fell from 24.57 m to 0.622 m, all 13 matched boxes were
within 2 m, and matched class accuracy reached 100%. Peak CUDA allocation was
347 MiB (444 MiB reserved). The scaler completed all 400 updates at scale 128;
BatchNorm recorded exactly 400 current-frame updates. Artifacts and before/after
visualizations are in `outputs/overfit/20260921T044415_973839Z/`.

At the final checkpoint, deterministic evaluation on the same batch gave loss
0.0398179 in FP32 and 0.0398377 in FP16. Maximum absolute differences were
0.004875 for class logits and 0.0005533 for encoded boxes; both forwards were
finite. `precision_comparison.json` records these checks. This verifies the
reduced one-sample diagnostic, not full-resolution or multi-scene stability.

Verification after this fix: the CPU suite passed 179 tests with seven CUDA
cases skipped; all three overfit tests passed when run with CUDA, including
the FP16/BF16 temporal-autocast regression cases.

The four-sample FP16 check was also run with the same reduced model, seed 42,
and learning rate 0.0005:

```bash
source venv/bin/activate
OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/ipaai-mpl PYTHONPATH=. python scripts/overfit.py --device cuda --precision fp16 --sample-indices 3 10 20 30 --steps 1600
```

These are four keyframes from the selected training scene, each with its own
three-frame history. Cycling through them for 1,600 updates gives 400 training
exposures per sample. All updates completed with finite losses/gradient norms,
and the fixed final endpoint passed all existing acceptance checks: mean loss
5.5618 -> 0.05878, matched mean xy error 24.53 m -> 1.677 m, 29/42 matched boxes
within 2 m, and 100% matched class accuracy. Peak allocated/reserved CUDA memory
was 421/534 MiB. Artifacts, checkpoint, and all four before/after visualizations
are in `outputs/overfit/20260921T044944_054868Z/`.

Localization fluctuated near the end, and 13 matched boxes still exceeded
2 m at the final checkpoint. This passes the declared tiny-set diagnostic but
does not demonstrate complete memorization or held-out generalization.

Final per-sample diagnostics (`per_sample_report.json`):

| Sample index | Targets | Mean matched xy error | Matched boxes within 2 m |
| --- | --- | --- | --- |
| 3 | 13 | 2.138 m | 8/13 |
| 10 | 11 | 1.437 m | 8/11 |
| 20 | 6 | 1.773 m | 4/6 |
| 30 | 12 | 1.349 m | 9/12 |

Each sample achieved 100% matched class accuracy and a majority of matched boxes
within 2 m. Final FP32 and FP16 evaluation remained finite on all four samples;
the largest encoded-box absolute difference was 0.000763. The saved scaler
confirms all 1,600 updates completed at scale 128 without skipped updates.

### Generic trainer extension points

`Trainer` already provides `_build_dataloader(dataset, sampler, shuffle)`,
`_move_batch_to_device(batch)`, and the DDP-safe `model_module` accessor. The
loader hook is called for train, validation, and optional test datasets during
initialization. Its base implementation retains the configured batch size,
workers, and pinning, shuffles only training data without a sampler, and does
not drop the last batch. Subclasses may override it to supply custom collation.
The device hook recursively moves tensors in dictionaries, lists, and tuples,
leaving metadata untouched. The base execution loops still consume `(X, y)`;
a detection subclass must provide its own execution and evaluation paths.

Scheduler timing is selected independently with `scheduler_interval`:

- `optimizer_step`: advance after each optimizer update.
- `epoch`: advance after the final optimizer update of each completed epoch,
  before validation callbacks/checkpoints at that boundary.
- `validation`: advance after each validation event; `ReduceLROnPlateau` uses
  validation loss and requires this interval.

The existing `validation` default remains for compatibility. New runs should
explicitly select `epoch` or `optimizer_step` for ordinary schedulers. Scheduler
state and interval are saved in checkpoints; loading a different interval is
rejected. Checkpoints without the interval field retain the legacy validation
interpretation.

The base-trainer follow-up fixed validation mode restoration (including on
exceptions), epoch-scheduler ordering before step-based boundary checkpoints,
and early rejection of invalid plateau scheduler timing or missing loss
metrics. The hooks themselves predated this follow-up. Trainer tests cover
custom collation, recursive transfer, use of the transfer hook in all execution
paths, crossed validation/scheduler cadences, plateau behavior, and boundary
checkpoint/resume timing. These tests use a small synthetic classification
problem to isolate generic infrastructure from the BEVFormer data pipeline.

### BEVFormerTrainer

`src/engine/bevformer_trainer.py` implements `BEVFormerTrainer(Trainer)`.
It reuses the base trainer's device setup, optimizer/scheduler/callback factories,
recursive tensor transfer, unwrapped model accessor, CSV writer, best-score
comparison, and checkpoint paths. One additive base hook, `_build_criterion`,
allows the subclass to construct `DetectionLoss` from `LossConfig`; generic
trainer loss construction is unchanged.

`BEVFormerTrainConfig` extends `TrainConfig` with precision, accumulation,
gradient clipping, seed, an optional successful-update limit, and checkpoint
cadence. Defaults are physical batch size 1, AdamW at 0.0005 with weight decay
0.01, FP16 autocast, accumulation 1, gradient clipping at 35, and epoch scheduler
timing. Loader settings in this training config take precedence over those in
`DataConfig`; geometry and target settings still come from `DataConfig`.

The subclass uses `bevformer_collate_fn` for variable-length targets and the same
`temporal_detection_forward` helper from `src/engine/temporal.py`. Historical frames
run in evaluation mode without gradients or weight-cache pollution; current
frames retain gradients and update BatchNorm normally. It does not cache temporal
states across training samples or parameter updates. Geometry and loss/matching
retain their existing FP32 policy.

Each micro-loss is divided by the configured accumulation count. The final
partial window is corrected to average over its actual count. GradScaler
unscales before clipping; skipped FP16 updates lower the scale and do not advance
the optimizer-step counter or an optimizer-step scheduler. Micro-batches and
successful optimizer updates are logged separately. Validation/checkpoint step
cadences refer to successful updates. Validation normally also runs at epoch
ends and always at clean step-limit stops; the overfit path disables epoch-end
validation because its epochs contain only one to four batches. Training mode is restored after validation.

Minimal usage with existing preprocessed datasets:

```python
import torch

from src.configs import BEVFormerTrainConfig, DataConfig, ModelConfig
from src.engine import BEVFormerTrainer
from src.models import BEVFormer
from src.utils import set_seed
from src.utils.data import build_nuscenes_dataloader

# Use a persisted scene manifest prepared earlier in the data pipeline.
data_config = DataConfig(manifest_path='path/to/scene_manifest.json')
train_dataset = build_nuscenes_dataloader(data_config, split='train').dataset
val_dataset = build_nuscenes_dataloader(data_config, split='validation').dataset
config = BEVFormerTrainConfig(
    precision='fp16',
    gradient_accumulation_steps=4,
    num_epochs=1,
    max_optimizer_steps=20,
    eval_strategy='steps',
    eval_steps=10,
    checkpoint_steps=10,
    save_fig=True
)
set_seed(config.seed, deterministic=False)
trainer = BEVFormerTrainer(
    model=BEVFormer(ModelConfig()),
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    data_config=data_config,
    config=config,
    device='cuda'
)
history, model = trainer.train()
```

For CPU checks, explicitly select `precision='fp32'` and `device='cpu'`.
BF16 is accepted only on a supported CUDA device. This first subclass targets
one device and rejects multi-process DDP; distributed validation aggregation and
rank-specific resume state remain separate work.

Each run saves its model/data/loss/train configuration, dataset identity and
available scene manifests, initialization provenance, named validation CSV rows,
per-update JSONL losses/gradient norms/LR/scaler/memory, latest validation metrics,
and decoded CPU predictions keyed by sample token. `save_fig=True` saves a latest
square BEV comparison for the first validation/test sample. The metric path uses
`NuScenesDetectionMetrics` on prepared ego-frame boxes: mAP, mATE, mASE, and mAOE
are diagnostic metrics; mAVE/mAAE/NDS remain unavailable. Full official global
result conversion/evaluation is not claimed by this training path.

Checkpoints retain one latest resumable state plus one best-model file per run.
The latest state is replaced atomically after completed accumulation windows;
it includes model, optimizer, scheduler, scaler, micro/update counters, epoch
position, accumulated losses, best score, history, callback state, and Python/
NumPy/PyTorch RNG states. Epoch-specific loader permutations make mid-epoch
resume reproducible. Call `trainer.load_checkpoint(path)` before `train()` on
an equivalently configured new instance. Epoch/step limits and logging location
may change; incompatible architecture/data/loss/optimizer/precision/accumulation
settings are rejected. Exact stochastic continuation requires deterministic
sample loading with zero workers; arbitrary worker-local augmentation state is
not saved. Mid-window checkpoints are rejected rather than silently dropping
accumulated gradients.

Tests cover analytical accumulation including final partial windows, scheduler
cadence, exact CPU mid-epoch dropout continuation, incompatible resume rejection,
FP16 overflow skipping, and real BEVFormer CPU/FP16/BF16 forward/backward and
validation. Real nuScenes integration checks use three target keyframes with
history, accumulate two micro-batches, exercise the final partial window, save,
reload, and continue another epoch. These short tests establish trainer
integration, not short-scene convergence. `scripts/train.py` is still the earlier
pipeline preview; connecting this subclass to that entry point is separate work.


### Consolidated overfit training and RNG ownership

`scripts/overfit.py` now selects and caches 1–4 raw preprocessed temporal samples,
constructs `BEVFormerTrainer`, and saves before/after visualizations. The small
`src/engine/overfit.py` utility only performs sample selection, FP32 matched-box
measurements, unchanged acceptance checks, and trainer orchestration. It has no
optimizer/backward/scaler loop. Temporal execution lives in
`src/engine/temporal.py`; its tests live in `tests/test_temporal.py`. Diagnostic
selection, acceptance boundaries and report behavior remain in
`tests/test_overfit.py`, while training mechanics remain in the trainer tests.

The overfit trainer explicitly selects `shuffle_train=False`,
`validation_precision='fp32'`, `validate_at_epoch_end=False`, step validation
at 25 updates, accumulation 1, clipping 35, AdamW with zero weight decay,
zero dropout, and `check_component_gradients=True`. It trains and evaluates
on the same fixed samples. A four-sample run has 400 short epochs for 1,600
updates; there is no epoch-based LR schedule in this diagnostic. Matched-box
measurements are computed before and after the run; intermediate trainer
validation additionally reports prepared-box nuScenes metrics. Skipped AMP
updates fail the overfit acceptance check, even if subsequent updates recover.

Both BEVFormer entry points call `set_seed(seed, deterministic=False)` before
model construction. The generic `set_seed` retains its strict default for
existing callers, but strict deterministic algorithms cannot run the installed
PyTorch CUDA `grid_sample` backward. Non-strict mode seeds Python, NumPy and
PyTorch without promising bitwise CUDA equality. The trainer no longer resets
these RNGs in its constructor. Its `seed` controls an independent DataLoader
generator and epoch-specific shuffle order. Checkpoints preserve the actual RNG
positions, and validation/replayed reads preserve training RNG state; replacing
these operations with reseeding would restart the sequence rather than resume it.
The selected deterministic-algorithm and cuDNN flags are recorded in the run and
checkpoint contract. Resume rejects a different or missing RNG policy instead
of assuming old checkpoints used the same settings. `PYTHONHASHSEED` set inside
Python affects child processes, not the current interpreter's existing hash seed.

Call `trainer.save_checkpoint()` normally. Optional base-API compatibility
arguments (`epoch`, `global_step`, `epoch_progress`, `epoch_state`) are checked
against the internal epoch, optimizer-step count, progress, and accumulated
loss totals. Inconsistent supplied values raise an error; none are silently
ignored. Internal checkpoint calls pass no redundant arguments.

The consolidated four-sample FP16 check passed at 1,600 optimizer updates with
zero skipped updates. Results are saved in
`outputs/overfit/20260921T161143_337669Z/report.json`, with individual sample
measurements in `per_sample_report.json` and square before/after BEV previews
alongside them. Total FP32 diagnostic loss fell from 5.56181 to 0.05064;
mean matched center error fell from 24.5307 m to 1.6169 m. Matched classification
accuracy reached 100%, with 33/42 centers within 2 m (per sample: 9/13, 8/11,
6/6, and 10/12). Peak CUDA allocation was 495.84 MiB and peak reservation was
676 MiB. These are fixed-sample optimization checks, not held-out accuracy;
box offsets remain visible in the previews.

After a session interruption, this run resumed from the saved update-600
checkpoint instead of restarting. Ten unsaved update-log entries were archived
in `interrupted_updates.jsonl` before their updates were replayed from the
checkpoint. The final report records `resumed_from_step=600`. CUDA sampling
backward remains non-strict, so this run need not reproduce the earlier
four-sample diagnostic bit for bit.

Verification for this consolidation included the full CPU suite (220 passed,
11 skipped), the CUDA temporal/trainer suite (19 passed), and targeted
RNG/checkpoint/order checks (9 passed).

### Complete-scene overfit diagnostic

The same overfit entry point can train every annotated keyframe of one selected
training scene, in chronological cyclic order:

```bash
source venv/bin/activate
OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/ipaai-mpl PYTHONPATH=. python scripts/overfit.py --scene --steps 1600 --precision fp16 --resume-check-step 137
```

`--scene` selects the first training scene by name in the persisted seeded
manifest. It is mutually exclusive with `--sample-indices`; the existing
one-to-four-sample mode remains available. Complete-chain checks reject missing
endpoints, missing intermediate frames, and nonchronological timestamps.
Preprocessed samples are cached on CPU, including their same-scene histories;
collation and device transfer happen one batch at a time. Historical BEV features
are rebuilt without gradients on every forward. Valid empty-target frames stay
in the scene. This diagnostic uses the same reduced model and optimization
settings as the fixed-sample check, rather than the full training defaults.

The optional resume check stops at an update boundary, constructs a fresh
trainer, restores its checkpoint, compares model/optimizer/scaler/RNG state and
the epoch cursor, then continues toward the original total update limit. This
is an intentional clean interruption, not a process-crash recovery test. Exact
CPU continuation is regression-tested; CUDA sampling backward is non-strict.

To continue an interrupted run without repeating its initial measurements or
previews, use `--resume-dir outputs/overfit/<run-directory>`. This restores the
saved selection, configs, seed, precision, and total update budget. An explicit
`--steps` can extend that budget. Checkpoint state is compared exactly by dtype
and value after moving comparison tensors to CPU, since optimizer step counters
may change device during PyTorch restoration. The next logged frame is checked
against the saved chronological cursor. Keep the original `initial.json`;
continuation fails if that baseline is missing.

Artifacts in the printed run directory include:

- `initial.json`: persisted initial aggregate and per-frame measurements.
- `per_sample_report.json`: final token-keyed losses, matched center errors,
  class predictions, target classes/ranges, and localization fractions.
- `report.json`: aggregate acceptance checks and peak CUDA memory. Thresholds
  are unchanged from the small-sample check; failure exits with a nonzero status.
- `resume_verification.json`: restored counters, next-frame identity, and state
  comparison results when the resume check is requested.
- `previews.json`: maps preview indices to sample tokens. Scene previews use
  the first, middle, and last keyframes; `before_*` and `after_*` files show
  square BEV comparisons and camera overlays.
- Nested trainer `updates.jsonl`: per-update component losses, sample tokens,
  gradient norms, AMP scale, and memory. Scene validation runs every five scene
  passes and at clean stops, using all scene frames in FP32.

All frames here are training frames. These measurements assess optimization and
localization on the memorized scene, not held-out model quality. A scene failure
must be investigated before moving to the ten-scene pilot.

The first complete-scene run is
`outputs/overfit/20260922T235514_536633Z`: scene-0187, all 39 keyframes, 377
prepared targets, 1,600 FP16 updates (about 41 passes), and zero skipped updates.
Checkpoint restoration at update 137 passed exact state/RNG comparisons;
update 138 consumed the expected next frame. Peak allocation/reservation was
396.83/552 MiB. A verifier initially attempted a cross-device tensor comparison
on AdamW step counters; after fixing that comparison, a fresh process continued
from update 137 without repeating training or replacing the initial baseline.

This run **failed localization acceptance**. Total FP32 loss fell from 5.59039
to 0.54585, and matched classification accuracy reached 100%, but mean matched
center error only fell from 23.4417 m to 16.4268 m. Only 18/377 centers (4.77%)
were within 2 m. Neither the halved-center-error requirement nor the majority
within-2-m requirement passed. The square BEV previews show misplaced boxes.

`localization_diagnostic.json` records the frame breakdown: the first 13 frames
average 22.66 m error, the middle 13 average 11.39 m, and the last 13 average
12.37 m. Near targets also have large errors, so distant objects alone do not
explain the failure. A read-only checkpoint experiment in
`batch_norm_diagnostic.json` restored the checkpoint before each frame and used
current-frame BatchNorm batch statistics, with history still in evaluation mode.
Error remained 15.96 m (14/377 within 2 m), compared with 16.43 m using saved
running statistics. Current-frame BatchNorm evaluation statistics therefore do
not account for most of the error; this does not rule out other normalization
effects during training.

The remaining issue is scene-wide box fitting, not missing component gradients
or AMP overflow. Chronological optimization and insufficient exposure are
hypotheses, not established causes: this run gave each frame roughly 41 updates
versus 400 in the successful four-sample run. Next controls should compare
shuffled target-frame order (preserving every sample's temporal history) and a
longer scene-only optimization budget before expanding the dataset. No
ten-scene pilot was started. Verification included 59 passing focused CPU tests
(five CUDA skips) and passing real-data scene-selection and trainer-resume checks.
