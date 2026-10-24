# AGENTS.md - BEVFormer-Lite Training Pipeline Current Spec

## Current Project Summary

This repository implements a from-scratch, reduced BEVFormer-style training
pipeline for camera-based 3D perception on nuScenes.

The immediate objective is not to reproduce the full 2022 BEVFormer leaderboard
result. The objective is to train a competent temporal BEV perception model that
can later serve as the downstream model for an inference-time data sanitization
operator.

The current target configuration is intentionally resource-conscious:

- dataset: nuScenes v1.0 trainval keyframes
- model input: synchronized RGB images from all 6 nuScenes cameras
- auxiliary sensor data: `LIDAR_TOP` is retained for later sanitization and
  cross-modal validation, but is not an input to the baseline BEVFormer model
- image resolution: approximately `450 x 800`, preserving the nuScenes aspect
  ratio
- shared image backbone: ResNet18
- image features: multi-scale FPN features
- target FPN scales: `1/16`, `1/32`, and `1/64`
- default FPN / BEV channel dimension: `128`, configurable to `256`
- BEV grid: `100 x 100`
- BEV perception range: approximately `[-51.2 m, 51.2 m]` on both ground-plane
  axes
- BEV resolution: approximately `1.024 m` per cell
- BEVFormer encoder layers: `1`
- temporal history: 3 earlier keyframes plus the current keyframe
- task: 3D object detection only
- training batch size: `1` per GPU, with gradient accumulation when needed
- training precision: configurable `fp32`, `fp16`, or `bf16`, with `fp16`
  automatic mixed precision as the default laptop training mode
- numerically sensitive geometry and matching operations: `fp32` even when the
  main model forward uses mixed precision

The multi-scale + `100 x 100` BEV + 1 encoder-layer combination is a deliberate
hybrid of the published BEVFormer ablations. It was not reported as a standalone
configuration in the paper, so its accuracy and memory use must be measured
rather than assumed.

Do not present this implementation as an exact reproduction of the published
BEVFormer configuration. Treat it as a BEVFormer-Lite research baseline whose
architecture choices are documented and reproducible.

### Larger pretrained experiment

The original ResNet18/128-width defaults remain available. The next notebook
and YAML experiment explicitly selects local ResNet50 with PyTorch
`IMAGENET1K_V1` weights, width 256, three BEV encoder layers, six decoder layers,
and two hidden layers in classification/regression branches. Retain 300 queries,
100×100 BEV, 450×800 images, and the same 180/20 scene manifest. Start with
physical batch 1 and accumulation 8 until GPU memory is measured.

Cache explicitly selected pretrained weights under `logs/pretrained`; record
architecture, weight identifier, and file SHA256. Freeze pretrained BatchNorm
running statistics while retaining trainable affine parameters. Apply a 0.1
backbone LR multiplier, 500-update linear warmup from one third of the base LR,
and cosine decay to a 0.001 LR ratio. Advance only on successful updates; save
scheduler state and its resolved horizon for equivalent resume.

Default object-query initialization uses standard deviation 1.0. Exclude target
annotations with zero combined LiDAR/radar points, retaining radar-only boxes.
Sensor counts filter labels only; LiDAR/radar are not model inputs. Preserve a
configuration switch for explicit comparisons with the old target protocol.

Validation defaults to chronological single-frame execution carrying BEV within
one scene. Reset memory for each evaluation pass, at scene boundaries, and at
sample-chain gaps; reject repeated/decreasing timestamps and scene revisits.
Training still rebuilds no-gradient historical windows. Overfit diagnostics may
explicitly use window validation. Changes to architecture, target filtering,
or evaluation protocol require a fresh run rather than silently resuming an old
checkpoint.

---

## Implementation Boundaries

The core model and training pipeline should be implemented in this repository.
Do not copy or wrap an existing BEVFormer, MMDetection3D, MMCV, or OpenMMLab
model implementation as the primary model path.

External dependencies are acceptable for infrastructure that is not the research
implementation itself. In particular:

- the official `nuscenes-devkit` may be used to inspect metadata, verify splits,
  and validate/evaluate nuScenes-format predictions
- torchvision or external pretrained weights may be used only if the experiment
  explicitly records that choice
- SciPy may be used for Hungarian assignment while the matching cost and model
  outputs remain implemented locally
- PyTorch tensor operations such as `grid_sample` should be preferred over a
  custom CUDA deformable-attention kernel in the first correct implementation

The first priority is a transparent, testable PyTorch implementation. Optimize
kernels only after correctness and end-to-end training are established.

---

## Target Code Surface

Recommended data and geometry modules:

- `src/utils/data/nuscenes_dataset.py`
  - scene-level manifest loading
  - temporal sample construction
  - six-camera image loading
  - LiDAR-path exposure for future sanitization work
  - nuScenes box/label loading
- `src/utils/data/nuscenes_splits.py`
  - deterministic scene-level subset generation
  - training/validation manifest persistence
  - split-integrity checks
- `src/utils/data/transforms.py`
  - image resize and normalization
  - camera-intrinsic rescaling
  - deterministic validation transforms
- `src/utils/geometry/frames.py`
  - quaternion/rotation helpers
  - sensor, ego, and global frame transforms
- `src/utils/geometry/projection.py`
  - BEV reference-point construction
  - 3D-to-camera projection
  - image-bound and positive-depth masking
- `src/utils/geometry/bev.py`
  - BEV coordinate conversion
  - ego-motion alignment of historical BEV features

Keep all model implementation modules directly in `src/models/`, without
subfolders for backbones, necks, attention, or heads. Use descriptive filenames
so the model components are visible together in one directory. Configuration,
loss, training, and data utilities retain their separate existing locations.

Recommended model modules:

- `src/models/resnet.py`
  - local ResNet18 implementation or repository-owned wrapper
  - intermediate feature outputs required by the FPN
- `src/models/fpn.py`
  - top-down feature pyramid
  - output levels at `1/16`, `1/32`, and `1/64`
- `src/models/deformable_attention.py`
  - PyTorch deformable sampling primitive
  - multi-head offsets and attention weights
  - chunked query execution when needed for VRAM
- `src/models/spatial_cross_attention.py`
  - project BEV pillar reference points into camera views
  - collect only hit views
  - aggregate multi-camera, multi-level image features
- `src/models/temporal_self_attention.py`
  - align the previous BEV using ego-motion
  - aggregate current BEV queries with aligned historical BEV
- `src/models/bevformer.py` (`BEVEncoder` and `BEVFormer` share this file)
  - one configurable BEVFormer encoder layer by default
  - temporal self-attention
  - spatial cross-attention
  - feed-forward block
- `src/models/detection_head.py`
  - DETR-style object queries and decoder
  - nuScenes class prediction
  - 3D box, yaw, and velocity prediction
- `src/models/bevformer.py`
  - shared camera backbone
  - multi-scale FPN
  - BEV encoder
  - detection head
  - explicit current/history BEV contract

Recommended loss, training, and evaluation modules:

- `src/loss/hungarian_matcher.py`
- `src/loss/detection_loss.py`
- `src/engine/trainer.py`
  - generic training infrastructure shared across projects
  - device/DDP setup
  - common DataLoader construction hooks
  - optimizer/scheduler/callback setup
  - logging, best-model selection, and checkpoint path management
- `src/engine/bevformer_trainer.py`
  - BEVFormer-specific batch collation and recursive device transfer
  - no-gradient historical BEV construction
  - current-frame differentiable forward
  - mixed precision and gradient scaling
  - gradient accumulation and clipping
  - component-loss accounting
  - optimizer-step-based training semantics
  - BEVFormer validation and detection prediction collection
- `src/engine/evaluator.py`
- `src/utils/checkpointing.py`
- `src/utils/metrics.py`

Recommended configuration and entry points:

- `src/configs/data_config.py`
- `src/configs/model_config.py`
- `src/configs/train_config.py`
- `scripts/build_nuscenes_manifest.py`
- `scripts/train.py`
- `scripts/evaluate.py`

Do not place reusable data, geometry, loss, or model logic directly in
`scripts/`.

---

## nuScenes Data Contract

### Dataset scope

The initial project should use nuScenes v1.0 trainval annotated keyframes rather
than the full high-frequency camera/LiDAR sweep release.

Each model sample is centered on one annotated keyframe at timestamp `t` and
contains:

- six synchronized camera images at `t`
- camera intrinsics and sensor extrinsics
- ego pose at `t`
- 3D object annotations at `t`
- up to three prior annotated keyframes from the same scene
- corresponding prior ego poses
- `LIDAR_TOP` path/token for the current keyframe, retained as auxiliary metadata

Do not cross scene boundaries when constructing temporal history.

### Scene-level training subset

Use a deterministic scene-level subset rather than dropping individual frames.
The target first full run selects 200 complete official nuScenes training scenes:
180 for BEVFormer training and 20 for model validation.

Recommended protocol:

- start from the official training-scene list
- select 200 complete training scenes with a fixed random seed
- split the selected scenes into 180 BEVFormer train and 20 model-validation
  scenes (a validation fraction of 0.1)
- keep the official nuScenes validation scenes untouched for the later
  sanitization/adversarial evaluation pipeline whenever practical
- persist selected scene names/tokens and the random seed to a JSON manifest

Do not sample every fourth keyframe from all scenes. Temporal continuity is part
of the model contract.

### Keyframe-only constraint

The metadata can reference non-keyframe sensor sweeps that are intentionally not
present in a keyframe-only installation.

The dataset implementation must therefore:

- obtain the current sensor files from the annotated `sample` record
- avoid blindly following arbitrary `sample_data.prev` / `sample_data.next`
  chains into missing non-keyframe sweeps
- build temporal history through prior annotated samples from the same scene
- fail loudly if a required keyframe camera or `LIDAR_TOP` file is missing

---

## Image and Calibration Contract

Images should be resized before entering the backbone while preserving geometry.

For an original intrinsic matrix

```text
K = [[fx,  0, cx],
     [ 0, fy, cy],
     [ 0,  0,  1]]
```

and resize factors `sx = new_width / old_width` and
`sy = new_height / old_height`, use

```text
K' = [[sx * fx,       0, sx * cx],
      [      0, sy * fy, sy * cy],
      [      0,       0,       1]]
```

Do not resize camera images without applying the same geometric update to the
intrinsics used by spatial cross-attention.

All geometry utilities must state the coordinate frame of every tensor. Do not
silently mix:

- camera sensor coordinates
- LiDAR sensor coordinates
- ego-vehicle coordinates
- global coordinates
- BEV grid coordinates
- normalized image sampling coordinates

Projection tests should verify known points through the complete transform chain.

---

## Backbone and Multi-Scale Feature Contract

### ResNet18

Use one shared ResNet18 across all six cameras. Camera views are separate batch
items through the shared backbone, not six independent backbones.

The backbone must expose intermediate feature maps needed to construct the FPN.
The first implementation should avoid deformable convolutions in the backbone.

ImageNet initialization is optional but must be controlled by configuration and
recorded in run metadata. A scratch run and a pretrained-backbone run are not the
same experimental condition.

### FPN

The preferred first full configuration is multi-scale rather than the paper's
configuration D single-scale setting.

Target FPN outputs:

- level 0: approximately `1/16` image resolution
- level 1: approximately `1/32` image resolution
- level 2: approximately `1/64` image resolution

Project all levels to a common channel dimension. Use `128` channels initially
for VRAM efficiency, with `256` available as a later ablation.

The FPN output contract should be:

```text
List[Tensor]
```

where each tensor has shape

```text
[B, N_camera, C, H_level, W_level]
```

before spatial cross-attention flattens or reorders dimensions internally.

---

## BEV Query Contract

Use a learnable BEV query grid with default shape:

```text
H_bev = 100
W_bev = 100
C_bev = model_dim
```

The ground-plane perception range should initially remain approximately:

```text
x in [-51.2, 51.2] meters
y in [-51.2, 51.2] meters
```

so each BEV cell represents approximately `1.024 m x 1.024 m`.

For each BEV cell:

1. convert the cell center to metric ego-frame coordinates
2. construct a small pillar of 3D reference points across height
3. use four reference heights initially
4. project the reference points into each camera
5. keep only cameras for which the point has positive depth and lands inside the
   image

The initial reference-height range may follow the paper's approximate
`[-5 m, 3 m]` range but must remain configurable.

---

## Deformable Attention Contract

### First implementation

Do not begin with a custom CUDA extension.

Implement sampling with normal PyTorch operations and
`torch.nn.functional.grid_sample(...)` so that:

- gradients flow through sampled image features
- predicted offsets and attention weights are trainable
- sampling coordinates are explicitly normalized to the convention expected by
  `grid_sample`
- out-of-image reference points are masked before aggregation

### Memory control

A naive tensor containing every query, camera, scale, height, head, and sampling
point at once can exceed laptop VRAM.

The attention implementation should support query chunking, for example:

```text
10,000 BEV queries
-> chunks of 512 or 1,024 queries
-> accumulate outputs
```

Chunk size is an implementation parameter, not part of the learned architecture.
Its value may be tuned to fit the RTX 4090 16 GB memory limit.

### Spatial cross-attention

Spatial cross-attention must aggregate information over:

- hit camera views
- reference heights
- FPN levels
- attention heads
- local sampling offsets

The output shape must return one feature vector per BEV query.

Do not replace spatial cross-attention with global attention as the default path.

---

## Temporal BEV Contract

### Historical sampling during training

For a training target at timestamp `t`, construct up to three earlier annotated
samples from the same scene within the intended temporal window.

Historical timestamps are used to recurrently construct a previous BEV state.
The default training behavior should be:

```text
t-3 -> B[t-3] -- no gradient
          |
t-2 -> B[t-2] -- no gradient
          |
t-1 -> B[t-1] -- no gradient
          |
          v
t   -> B[t] -> detection head -> loss -> backpropagation
```

Do not retain full autograd graphs for the historical frames unless an explicit
experiment changes the training contract.

### Ego-motion alignment

Before temporal attention at `t`, align `B[t-1]` into the current ego frame.

The implementation must test translation and yaw alignment independently before
combining them.

For the first keyframe of a scene, temporal attention should operate without
history using the current BEV-query representation in place of a prior BEV.

### Inference state

Inference proceeds chronologically within each scene.

The model interface should make the temporal state explicit:

```python
current_output, current_bev = model(
    images,
    calibration,
    ego_motion,
    previous_bev=previous_bev,
)
```

Reset `previous_bev` at scene boundaries.

This explicit state contract is important because a later inference-time
sanitization operator will control whether and how the current observation is
allowed to update temporal memory.

---

## BEVFormer Encoder Contract

The default BEV encoder contains one layer with this order:

```text
BEV queries
-> temporal self-attention
-> residual + normalization
-> spatial cross-attention
-> residual + normalization
-> feed-forward network
-> residual + normalization
-> current BEV
```

Keep the number of encoder layers configurable so that the one-layer model can
later be compared against deeper variants.

Do not remove temporal self-attention in the primary baseline. Temporal memory is
part of the later sanitization research question.

---

## 3D Detection Head Contract

The primary baseline should use a compact DETR-style 3D detection head so that
the training objective remains close to BEVFormer.

Keep the following configurable:

- number of object queries
- number of decoder layers
- model dimension
- number of attention heads

For the laptop baseline, prefer a reduced decoder rather than the full published
head. A reasonable initial range is approximately 300 object queries and 2-3
decoder layers, followed by adjustment based on validation behavior.

Predict the nuScenes detection categories and a documented 3D box representation.
The representation must include enough information to recover:

- center position
- box dimensions
- yaw/orientation
- planar velocity when velocity evaluation is enabled

Choose one box parameterization and use it consistently in:

- target encoding
- Hungarian matching
- regression loss
- decoding
- nuScenes-format evaluation

Do not silently change box conventions between modules.

A CenterPoint-style head is an allowed later simplification only if the DETR-style
head becomes the dominant engineering bottleneck. Such a change must be treated
as a new model variant rather than the same baseline.

---

## Matching and Loss Contract

Use one-to-one Hungarian assignment between predicted object queries and ground
truth objects.

The first loss implementation should include:

- focal or equivalent classification loss
- L1 regression loss over normalized 3D box parameters
- optional velocity regression when velocity is part of the target

Keep matching costs and training-loss weights separately configurable.

A paper-like starting point is:

```text
classification weight = 2.0
box L1 weight = 0.25
```

but the local implementation must log the actual values used for every run.

Loss code must fail loudly on:

- NaN/Inf targets
- invalid box dimensions
- mismatched class indices
- empty tensors in unsupported cases
- inconsistent batch/query dimensions

Handle valid empty-ground-truth frames explicitly rather than crashing inside the
matcher.

---

## Precision Contract

### Configurable precision modes

Training precision must be explicit and reproducible. Support:

```text
precision = 'fp32' | 'fp16' | 'bf16'
```

Use `fp16` automatic mixed precision as the default for the RTX 4090 Laptop GPU.
Do not convert the entire model with `model.half()` as the default training path.
Keep model parameters and optimizer state in their normal PyTorch precision and
use `torch.autocast(...)` for eligible forward operations.

`fp32` remains available for debugging, numerical cross-checks, and tests.
`bf16` is an optional alternative when the installed PyTorch/CUDA stack supports
it reliably.

### Operations allowed under autocast

The following model operations may use the configured mixed precision when
PyTorch autocast supports them:

- ResNet18 convolutions
- FPN convolutions
- linear projections
- attention matrix operations
- BEV feature tensors
- DETR-style decoder operations
- classification and box-regression heads

Do not manually force every intermediate tensor to half precision.

### Operations kept in FP32

Keep numerically sensitive geometric operations in `fp32`, including:

- camera intrinsic matrices
- sensor extrinsics
- ego poses
- quaternion and rotation-matrix calculations
- metric BEV reference points
- sensor/ego/global/camera coordinate transforms
- perspective projection and depth division
- normalized image sampling coordinates
- ego-motion transform construction
- BEV warp coordinate construction

The feature maps sampled by `grid_sample(...)` may be under autocast, but the
sampling locations should be constructed from `fp32` geometry.

Hungarian matching is non-differentiable assignment logic and should also use
`fp32` matching costs. Cast predicted class/box values to `fp32` for matching
when the model forward ran under autocast.

Accumulate logged scalar losses and metrics in normal Python floats or `fp32`/
`fp64` reduction tensors rather than relying on long-running `fp16`
accumulation.

### FP16 gradient scaling

When `precision='fp16'` on CUDA:

- use `torch.amp.GradScaler`
- scale the normalized loss before `backward()`
- unscale gradients before gradient clipping
- call `scaler.step(optimizer)` instead of `optimizer.step()`
- call `scaler.update()` after each optimizer update

Disable gradient scaling for `fp32` and normally for `bf16`.

The scaler state is part of the resumable training state and must be saved and
restored in checkpoints.

### Precision verification

Before the first full run:

1. compare one deterministic `fp32` forward against one mixed-precision forward
   on the same batch
2. verify all losses are finite
3. verify geometric projections are unchanged within a tight tolerance because
   they remain `fp32`
4. run a mixed-precision forward/backward smoke test
5. log peak allocated and reserved CUDA memory

Mixed precision is a resource strategy, not a change to the research task.
Record the precision mode in every run artifact.

---

## Training Contract

### Resource-aware defaults

The first full training configuration should assume one RTX 4090 Laptop GPU with
16 GB VRAM.

Use:

- physical batch size `1`
- automatic mixed precision
- gradient accumulation for a larger effective batch when needed
- gradient clipping
- pinned-memory DataLoader transfers when beneficial
- conservative DataLoader worker count on Windows
- checkpoint retention limits so training does not consume the remaining SSD
  space

Log peak GPU memory during early runs.

### Optimization

Start with AdamW and a configurable learning-rate schedule.

Do not blindly copy the full BEVFormer learning rate when the backbone, batch
size, model width, and dataset size differ substantially. Establish the learning
rate with short stability runs first.

Support separate backbone and non-backbone learning-rate multipliers if needed.

### Training stages

Do not start with a long 24-epoch full-subset run.

Use the following escalation:

1. one-batch forward/backward test
2. overfit 1-4 target samples
3. overfit one short scene
4. train on approximately 10 scenes
5. train on the selected 180 training scenes, using the 20 model-validation scenes

Do not proceed to the next stage while the previous stage shows unexplained loss,
geometry, memory, or decoding failures.

---

## Validation and Evaluation Contract

### Baseline correctness metrics

Track at minimum:

- total training loss
- classification loss
- box-regression loss
- gradient norm
- learning rate
- peak GPU memory
- validation detection metrics

Use the official nuScenes-format evaluator when possible for final model-quality
reporting.

The clean baseline does not need to reproduce the paper's NDS. It does need to be
competent enough that later adversarial degradation and sanitization recovery are
meaningful.

### Qualitative validation

Add visualization utilities for:

- projected BEV reference points on camera images
- predicted and ground-truth 3D boxes in BEV
- predicted 3D boxes projected back onto cameras
- temporal BEV alignment before and after ego-motion compensation

Geometry visualizations are debugging tools, not optional presentation code.

---

## Trainer Architecture Contract

### Role of the generic `Trainer`

Keep `src/engine/trainer.py` as the reusable infrastructure layer. Do not make
the generic trainer understand BEVFormer-specific temporal state, Hungarian
matching, nuScenes box decoding, or detection evaluation.

The base trainer should remain usable by existing projects while being made
cleanly subclassable. Prefer small protected hooks over copying the entire base
class.

The base trainer should continue to own:

- device resolution
- optional DDP wrapping
- common configuration resolution
- optimizer construction
- scheduler construction
- callback construction
- run-directory and logging-path setup
- generic CSV logging
- common best-model comparison utilities
- common checkpoint path management

### Required base-trainer refactor

Before implementing the full `BEVFormerTrainer`, make the following additive
improvements to `Trainer` without changing its default behavior.

1. Add a DataLoader construction hook such as:

   ```python
   _build_dataloader(dataset, sampler, shuffle)
   ```

   The base implementation should reproduce the current DataLoader behavior.
   A subclass must be able to override it to provide a custom `collate_fn`,
   persistent-worker settings, or other task-specific loading behavior.

2. Add a recursive or overridable batch-to-device hook such as:

   ```python
   _move_batch_to_device(batch)
   ```

   The base implementation may preserve the current `(X, y)` behavior, but a
   subclass must be able to move nested dictionaries/lists of tensors while
   leaving strings, tokens, file paths, and other metadata on the CPU.

3. Keep `model_module` as the canonical unwrapped model accessor when DDP is
   active.

4. Separate scheduler timing from validation timing. Support an explicit
   scheduler interval such as:

   ```text
   scheduler_interval = 'optimizer_step' | 'epoch' | 'validation'
   ```

   Do not advance a normal cosine/step scheduler merely because a validation
   event occurred. `ReduceLROnPlateau` naturally belongs to the validation
   interval.

5. Preserve the existing trainer API and behavior for projects that do not use
   the new hooks. Do not turn the base class into a BEVFormer-specific trainer.

### `BEVFormerTrainer`

Implement `BEVFormerTrainer(Trainer)` in `src/engine/bevformer_trainer.py`.

The subclass should reuse the generic trainer's infrastructure but own the
task-specific execution path.

Its responsibilities include:

- constructing DataLoaders with `bevformer_collate_fn`
- receiving dictionary batches instead of forcing an `(X, y)` contract
- recursively moving tensor fields to the selected device
- keeping sample/scene tokens and file-path metadata on CPU
- recurrently constructing historical BEV state under `torch.no_grad()`
- running the current frame with gradients enabled
- applying the configured autocast precision policy
- computing a dictionary of detection losses
- applying gradient accumulation
- applying FP16 gradient scaling when enabled
- unscaling before gradient clipping
- counting optimizer steps separately from physical micro-batches
- running detection-specific validation
- collecting nuScenes-format predictions for evaluation
- saving/restoring BEVFormer-specific resumable training state

Do not place Hungarian matching, box target encoding, prediction decoding, or
nuScenes metric formulas directly in the trainer. Keep those responsibilities
in the loss, model-head, and evaluator modules.

### Batch contract

The BEVFormer DataLoader should emit a dictionary similar to:

```text
{
    images,
    camera_intrinsics,
    camera_extrinsics,
    ego_poses,
    history_valid_mask,
    targets,
    sample_tokens,
    scene_tokens,
}
```

A typical image tensor contract is:

```text
[B, T, N_camera, 3, H, W]
```

with `T <= 4` and `N_camera = 6`.

`targets` should remain a list/dictionary structure that supports a variable
number of ground-truth objects per current frame. Do not pad object targets only
to satisfy the generic trainer.

### Temporal forward contract

Isolate temporal behavior in a dedicated helper rather than embedding all logic
directly in `train()`.

Conceptually:

```text
history frames
    -> recurrent BEV construction under no_grad()
    -> previous_bev
current frame + previous_bev
    -> differentiable BEVFormer forward
    -> prediction dictionary
    -> Hungarian matching / detection loss
```

Historical frames must not retain their full autograd graphs under the default
training contract.

### Loss dictionary contract

Prefer the detection criterion to return named components, for example:

```text
{
    'loss': total_loss,
    'loss_cls': classification_loss,
    'loss_bbox': box_regression_loss,
    'loss_velocity': velocity_loss,
}
```

The trainer should log available components separately. Do not collapse all
diagnostics into a single generic `train_metric`.

### Gradient accumulation and step semantics

Use separate concepts for:

```text
micro_step
optimizer_step
```

A `micro_step` is one physical DataLoader batch. An `optimizer_step` occurs only
after the configured number of accumulated micro-batches, or at the final
partial accumulation group.

Normalize the loss by `gradient_accumulation_steps` before backpropagation.

Use `optimizer_step` as the preferred global-step meaning for:

- optimizer-aware learning-rate schedules
- step-based validation cadence
- checkpoint cadence
- training logs that describe parameter updates

Do not zero gradients after every micro-batch. Zero them before an accumulation
window and after an optimizer update.

### Detection evaluation

Override the generic array-based evaluation path. BEVFormer evaluation should
operate on decoded detections and sample tokens:

```text
raw query predictions
-> decode metric boxes
-> confidence selection
-> nuScenes coordinate/result conversion
-> prediction collection by sample_token
-> evaluator
```

Do not apply generic classification-only `softmax`/`sigmoid` post-processing or
assume predictions and targets can be concatenated into one fixed NumPy array.

---

## Checkpoint and Reproducibility Contract

Each run should persist:

- model configuration
- data configuration
- optimizer/scheduler configuration
- scheduler interval
- precision mode
- gradient-accumulation steps
- gradient-clipping configuration
- random seeds
- selected scene manifest
- input resolution
- camera normalization values
- BEV range and resolution
- FPN levels and channel width
- number of BEV encoder layers
- number of object queries / decoder layers
- backbone initialization source
- best validation checkpoint
- latest resumable checkpoint

When mixed precision or gradient accumulation is active, resumable checkpoints
must also persist the state required for an equivalent continuation, including:

- AMP `GradScaler` state when `precision='fp16'`
- optimizer-step/global-step count
- micro-batch position when mid-epoch resume is supported
- accumulated epoch metrics needed by the logging contract

Do not save every epoch indefinitely. Keep a bounded number of resumable
checkpoints plus the best model.

A checkpoint must be sufficient to resume training without reconstructing hidden
state from notebook variables.

---

## Future Sanitization Integration Boundary

The sanitization operator is not part of BEVFormer training.

The baseline model should nevertheless expose the information needed later:

- current camera inputs
- camera/LiDAR calibration
- auxiliary LiDAR keyframe path/token
- current BEV candidate
- previous aligned BEV
- detection outputs/features needed for sensitivity or distributional analysis

Every inference sample will later receive a trust coefficient `tau` from an
external sanitization operator.

Do not hard-code a `tau` mechanism into the training loss or training dataset at
this stage.

The temporal inference API should be designed so a later wrapper can control
whether a low-trust current observation is committed to temporal memory without
rewriting the entire model.

---

## Adversarial Generation and Robustness Evaluation Contract

After freezing the clean baseline, generate reproducible adversarial observations
for detector evaluation and later inference-time sanitization experiments. This
work must not change the trained model, its training objective, or its weights.

Reference: Xie et al., *On the Adversarial Robustness of Camera-based 3D Object
Detection*, [Sections 4-5](https://arxiv.org/pdf/2301.10766). The reference studies
pixel and patch attacks with classification and localization objectives. Its
relative localization-robustness findings motivate testing both objectives;
they do not establish robustness for this local model. The protocol below is a
documented adaptation, not an exact reproduction of the reference experiments.

### Frozen baseline and scene partitions

- Use the completed epoch-16 full checkpoint as the initial attack baseline.
  Record its SHA256 and saved model/data contract; do not resolve a changing
  "latest checkpoint" during an experiment.
- Keep the detector architecture and weights fixed across clean, adversarial,
  and sanitized evaluation. Selecting a different checkpoint defines a new
  experiment and requires regenerating or explicitly labeling transferred attacks.
- The completed run used 700 official training scenes and 150 official validation
  scenes. The earlier 180/20 defaults do not redefine this checkpoint's split.
- Persist a deterministic scene-level partition of the 150 validation scenes:
  30 development scenes and 120 evaluation scenes, with a recorded seed and a
  fixed small development subset for smoke tests.
- Freeze evaluation scenes before sanitizer development. Tune attack strength
  and sanitizer settings only on development scenes.
- These scenes were already used to monitor detector training. Describe the
  evaluation partition as held out from sanitizer development, not as an entirely
  untouched detector test set.
- Preserve complete chronological scenes. Do not automatically use nuScenes-mini
  without checking overlap with detector training data.

### White-box threat model

The attacker knows the detector, checkpoint, preprocessing, calibration,
annotations, and preceding observations. This is an annotation-assisted digital
camera-input attack, not a demonstrated physical-world attack.

The attacker may modify RGB values after deterministic resize to `450 x 800`
and before normalization. Define budgets in RGB `[0, 1]`, never in normalized
feature units. A native-resolution attack is a separate future experiment.

Keep labels, sample identities, timestamps, ego poses, calibration, and LiDAR
unchanged. LiDAR remains auxiliary metadata and is not a detector input.

Support explicit camera masks:

- primary setting: `CAM_FRONT` only
- stress setting: all six cameras jointly
- later ablations: other fixed individual cameras or recorded camera subsets

The six-camera setting uses one fused detection objective, with gradients to
each selected image and an independent perturbation per camera. An object seen
in overlapping cameras has one 3D annotation, not one target per view. Its loss
may affect multiple images. Do not multiply the per-pixel budget by camera count
or claim that independently perturbed views represent a consistent physical
surface. Never select the worst camera silently.

### Pixel PGD contract

Implement untargeted projected gradient ascent on the final decoder's
classification loss. Reuse sigmoid focal classification and Hungarian matching
from the local implementation; do not substitute softmax classification or use
the sum of intermediate decoder losses as the default attack objective.

Initial configurable defaults:

```text
norm = Linf
epsilon = 5 / 255
step_size = 1 / 255
iterations = 20
random_start = uniform within the perturbation budget
restarts = 1
precision = fp32
```

On development scenes, compare budgets `1/255`, `2/255`, `5/255`, and `8/255`,
iteration counts 10, 20, and 50, and one versus three restarts. These are local
defaults rather than the reference paper's exact settings. Establish attack
strength before interpreting weak degradation as model robustness.

For each iteration:

1. Forward the current perturbed images with fixed preceding BEV state.
2. Compute matching without gradients and evaluate the chosen differentiable
   objective on raw model outputs.
3. Use `torch.autograd.grad` for image gradients only.
4. Take a gradient-sign ascent step and project into both the `Linf` budget and
   RGB `[0, 1]`; leave unselected cameras exactly unchanged.
5. Detach the updated image before the next iteration.

Keep the highest-objective evaluated candidate across iterations and restarts,
including the clean input. Run the detector in evaluation mode with frozen
parameters and BatchNorm statistics. Do not use an optimizer to update weights.
Do not differentiate through the no-gradient prediction decoder.

For corrected-gradient PGD and patch experiments, explicitly select
`decoder_gradient_policy='full'` to retain current-frame decoder reference
derivatives. This preserves forward values and frozen detector weights; previous
BEV history remains detached. Keep `detached` for historical experiment
compatibility, and use a new run identity when changing the policy.

Record empty-target, ineffective-attack, and nonfinite-failure statuses explicitly.
Keep scheduled samples in evaluation, including unsuccessful attacks; fail or
clearly mark incomplete runs rather than silently dropping numerical failures.
Include bounded random noise as a control.

### Patch attack contract

Attack support and objective are independent configuration choices. Evaluate
pixel classification, pixel localization, patch classification, and patch
localization as separately identified conditions.

Start with object-centered digital patches:

1. Select one eligible object deterministically and record its annotation and
   instance tokens. Localization tests require an initially correct detection.
2. Project its 3D box into selected camera views using existing geometry helpers.
   Positive depth and image intersection establish projection eligibility, not
   actual visibility through occluders.
3. Place a rectangular mask around the projected object center, with dimensions
   proportional to its projected image rectangle. Clip to the image and record
   invalid or empty placements explicitly.
4. Fix the mask during optimization and optimize RGB content inside it only.

Use the compositing rule:

```text
adversarial_image = (1 - mask) * clean_image + mask * patch
```

The patch may use the full RGB range. Its primary budget is spatial extent;
outside-mask pixels remain unchanged. Define linear scale `s` explicitly:
patch width and height are each `s` times the projected object rectangle.
Start with `s` in `[0.1, 0.2, 0.3, 0.4]`; the unclipped relative area is `s**2`.
Record actual pixel area, camera-image area fraction, clipping, and any rounding
or minimum-size policy. Later multi-object attacks must cap total patched area.

Reuse the classification objective with masked gradients. For localization,
start with planar center error in meters and add a separate wrap-safe orientation
objective. Document weights before introducing a combined objective. Do not
include velocity, which the frozen checkpoint does not predict.

For object-specific localization, establish the clean query/target association
and hold it fixed during optimization. Evaluate final decoded detections, not
only that query: another query may still detect the target. Report target
survival and localization error together. A disappeared detection is a detection
failure, not an omitted observation that improves mean localization error.

Compare optimized patches against random-texture and constant-color patches
with identical masks to separate adversarial effects from ordinary occlusion.

The same object may receive jointly optimized patches in multiple eligible
camera views. Independent view textures are allowed for the initial digital
attack. Physical consistency requires a future explicit 3D surface and renderer.

### Temporal attack and memory contract

Separate obtaining previous state, evaluating a candidate observation, and
committing the selected state. Preserve existing ordinary chronological inference
behavior. The current no-gradient, state-committing inference helper must not be
called repeatedly as the PGD optimization path.

Support three explicitly labeled protocols:

- isolated-frame: optimize against clean chronological history; commit clean
  history for subsequent isolated tests. This is a counterfactual diagnostic,
  not continuous attacked deployment.
- burst: attack a predetermined interval with clean frames before and after it;
  measure memory contamination and subsequent recovery.
- continuous: attack every scheduled frame and carry the committed adversarial
  BEV into the next timestamp.

During all iterations for a timestamp, hold preceding BEV fixed and detached.
Trial candidates must never mutate persistent memory. Commit only the selected
final observation. Start a new perturbation at the next timestamp and propagate
its consequences through the committed BEV. The initial attack is causal, with
no gradient through historical states and no access to future frames.

Preserve scene-boundary and sample-chain-gap resets, reject repeated/decreasing
timestamps, and record warmup and attack intervals. A scene may start without
history; any clean warmup must be explicit rather than an undocumented advantage.

For temporal patches, follow the selected object's instance token and recompute
placement as it moves. Log visibility gaps without silently switching objects.
Distinguish:

- reoptimized digital patches whose content may change at every frame
- persistent textures learned on development scenes and frozen for evaluation

Optimizing a texture over an entire evaluation clip is a separate offline,
future-aware threat model. It must not be labeled as the initial causal attack.

### Clean, adversarial, and sanitizer comparison

Evaluate four arms with identical checkpoint, samples, frame ordering, label
filters, decoding settings, and metric implementation:

```text
clean observations                  -> detector
saved adversarial observations      -> detector
saved adversarial observations      -> sanitizer -> detector
clean observations                  -> sanitizer -> detector
```

Each arm owns independent temporal state. In continuous evaluation, sanitized
history must come from that arm's processed observations, never borrowed clean
or adversarial BEV. Replay the same saved attacks for fair sanitizer comparisons.

The sanitizer interface may consume current images, calibration, previous state,
and available auxiliary sensor metadata. Record any use of LiDAR. It may return
processed observations, diagnostics, and an explicit memory-update decision.
Implement an identity adapter first; do not invent a sanitizer or claim recovery
before a real implementation is integrated.

Never expose clean reference images, labels, attack masks, or target identities
to the sanitizer at inference. Those remain generation/evaluation annotations.
Sanitized-clean evaluation measures the sanitizer's cost on benign observations.

Initial saved attacks target the bare detector. Their sanitized replay measures
recovery against those attacks, not adaptive white-box robustness of the defended
pipeline. Later evaluation must attack the complete sanitizer-plus-detector
system before making such a claim.

Report mAP, per-class AP, mATE, mASE, mAOE, detection coverage, target survival,
absolute/relative mAP degradation, sanitizer recovery, clean-performance cost,
runtime, memory, achieved attack budget, and attack coverage. Define denominators
and report recovery ratios as unavailable when the attack causes no degradation.
Recompute clean metrics on the exact attack subset; do not compare subset attacks
against the full-validation mAP. Keep display confidence thresholds separate from
metric decoding settings. Label local diagnostic metrics accurately.

NDS, mAVE, and mAAE remain unavailable for this checkpoint. Do not fabricate
velocity/attribute predictions or introduce a reduced-metric score called NDS.

### Adversarial artifacts and repository organization

Keep original nuScenes data immutable. Use this artifact layout:

```text
configs/adversarial/
    pgd.yaml
    patch.yaml
    scenes.json
data/adversarial/<experiment>/<attack_id>/
    manifest.json
    records.jsonl
    perturbations/<scene_token>/<sample_token>.npz
    patches/
logs/adversarial/<experiment>/<run_id>/
    config.json
    environment.json
    source.json
    generation.jsonl
outputs/adversarial/<experiment>/<run_id>/
    metrics.json
    per_class.csv
    predictions/
    figures/
    videos/
```

Store FP32 perturbations for attacked cameras only; clean-camera deltas are
implicit zeros. Reconstruct against deterministic resized clean inputs. Preserve
patch textures, masks, placement, instance identity, and realized area so replay
does not depend on visualization exports. JPEG and video are not canonical attack
artifacts. Validate bounds and prediction equivalence after serialization.

Record source sample/camera tokens and image hashes, checkpoint/preprocessing
hashes, configuration, seed, objective, temporal protocol, predecessor relations,
selected iteration/restart, attack status, and measured perturbation statistics.
Keep large generated artifacts out of Git and retain small configuration and
provenance records. Attack masks belong with their attack artifacts; future
sanitizer calibration manifests remain under `calibrations/`.

Benchmark storage before full generation: an uncompressed FP32 delta at
`450 x 800` costs about 4.32 MB per camera or 25.92 MB for all six cameras per
keyframe. Retain selected candidates, not every optimization iterate. Use atomic
writes and initially resume at scene boundaries, deterministically regenerating
an interrupted scene. Do not append duplicate sample records on resume.

New implementation files:

- `src/configs/attack_config.py`: validated attack and experiment settings
- `src/attacks/__init__.py`: attack package exports
- `src/attacks/pgd.py`: input-gradient optimization, projection, and restarts
- `src/attacks/objectives.py`: classification and localization objectives
- `src/attacks/patch.py`: masked optimization and texture constraints
- `src/attacks/patch_geometry.py`: projection-based placement and area accounting
- `src/engine/adversarial.py`: frozen experiment identity and clean reference evaluation
- `src/engine/adversarial_corpus.py`: PGD diagnostics, generation, and replay
- `src/engine/adversarial_workflow.py`: development sweeps, selection, and reporting
- `src/engine/patch_evaluation.py`: shared single-frame and multi-scene patch evaluation
- `src/engine/observation_processing.py`: sanitizer interface and identity adapter
- `src/utils/data/adversarial_dataset.py`: artifact validation, storage, and replay
- `scripts/generate_adversarial.py`: diagnostic, corpus, replay, report-phases,
  sweep, workflow, and report-repeats subcommands
- `scripts/evaluate_robustness.py`: paired-evaluation entry point
- `tests/test_adversarial.py`: attack and replay correctness tests

Extend these existing files:

- `src/engine/temporal.py`: candidate evaluation and explicit state commitment
- `src/engine/evaluator.py`: reusable checkpoint/data setup and video exports
- `src/utils/viz/video.py`: standard and adversarial video-frame renderers
- `scripts/evaluate.py`: detection and adversarial video modes
- `src/utils/data/transforms.py`: reusable resize/normalization operations while
  preserving existing preprocessing numerics
- `src/utils/metrics.py`: reuse detection metrics and add paired-summary helpers
- `src/utils/viz/video.py`: reuse camera/BEV panels for all comparison arms and
  highlight attack support and selected targets
- `scripts/evaluate.py`: visualization from an adversarial artifact manifest
- relevant `__init__.py` files: exports in dependency order
- existing integration/visualization tests: CLI, temporal, and rendering coverage
- `README.md` and `.gitignore`: usage and generated-artifact policies

Keep reusable logic in `src/` and explicit `parse_args()` / `main(...)` launch
structure in scripts. Reuse local geometry, matching, loss, metrics, and plotting
helpers rather than copying external detector or attack frameworks. Use one
scene per worker; distribute complete scenes across GPUs without DDP gradient
synchronization. Benchmark FP32 input-gradient memory before scaling up.

---

## Integration Rules

1. Implement and test coordinate transforms before implementing spatial
   cross-attention.
2. Keep data loading, geometry, model layers, loss, and training logic in separate
   modules.
3. Keep all six camera views synchronized to one target sample.
4. Keep temporal sequences inside a single scene.
5. Scale camera intrinsics whenever images are resized.
6. Keep coordinate-frame names explicit in variable names and docstrings where
   ambiguity is possible.
7. Do not assume non-keyframe sweeps are installed.
8. Preserve the explicit previous-BEV/current-BEV interface.
9. Do not add LiDAR as a BEVFormer model input during the baseline phase.
10. Do not add map segmentation until 3D detection training is stable.
11. Prefer correctness and inspectability over custom fused CUDA kernels.
12. Add optimized paths only after tests show numerical agreement with the simple
    implementation.
13. Record every architectural departure from the published BEVFormer design in
    the run configuration and README.

---

## Code Implementation Plan

Implement the training pipeline in this order.

### Phase 1: Dataset, splits, and geometry

1. Add nuScenes metadata loading and scene manifests.
   - Load the six keyframe cameras and current `LIDAR_TOP` token/path.
   - Persist deterministic train/model-val scene manifests.
   - Verify no scene appears in both manifests.

2. Add temporal sample construction.
   - Resolve the current annotated sample and up to three prior annotated samples.
   - Never cross scene boundaries.
   - Return explicit valid-history masks for early-scene samples.

3. Add image preprocessing.
   - Resize toward `450 x 800`.
   - Normalize images consistently.
   - Rescale camera intrinsics with the exact resize factors.

4. Add coordinate-frame transforms.
   - sensor -> ego
   - ego -> global
   - global -> current ego
   - current ego -> camera
   - unit-test each transform and round trip

5. Add BEV-grid and camera-projection utilities.
   - `100 x 100` metric BEV grid.
   - configurable height anchors.
   - camera hit-view masks.
   - normalized `grid_sample` coordinates.

Do not begin BEV attention until projection visualizations are correct.

### Phase 2: Backbone and feature pyramid

1. Implement or integrate the repository's ResNet18 backbone.
   - Expose the intermediate stages needed by FPN.
   - Verify one set of weights is shared by all six cameras.

2. Implement the multi-scale FPN.
   - Produce approximately `1/16`, `1/32`, and `1/64` levels.
   - Project each level to the common model dimension.
   - Verify exact shapes for `450 x 800` and any alternate configured resolution.

3. Add batched six-camera feature extraction.
   - Flatten camera dimension into the batch for the backbone when convenient.
   - Restore `[B, N_camera, ...]` before camera-aware attention.

### Phase 3: Spatial BEV construction

1. Implement the deformable sampling primitive with `grid_sample`.
   - single feature level first
   - one camera first
   - then multiple cameras
   - then multiple scales

2. Implement spatial cross-attention.
   - BEV query -> pillar reference points.
   - reference points -> hit camera projections.
   - learned offsets and attention weights.
   - multi-level feature sampling and aggregation.

3. Add query chunking.
   - Make chunk size configurable.
   - Verify chunked and unchunked outputs agree on small tests.

4. Build the one-layer spatial BEV encoder without temporal history first.
   - Confirm end-to-end gradients reach the backbone.

### Phase 4: Temporal BEV

1. Implement ego-motion BEV warping/alignment.
2. Implement temporal self-attention.
3. Handle first-sample/no-history behavior.
4. Add recurrent history construction under `torch.no_grad()`.
5. Test chronological inference state and scene resets.

This phase is complete only when previous BEV state changes the current output in
controlled tests and temporal alignment is visually plausible.

### Phase 5: Detection head and losses

1. Implement the compact DETR-style decoder.
2. Define the exact normalized 3D box target representation.
3. Implement class and box prediction heads.
4. Implement Hungarian matching.
5. Implement classification and L1 box losses.
6. Decode predictions back to metric nuScenes boxes.
7. Add optional velocity prediction after static box training is stable if needed.

Overfit a tiny target set before starting normal training.

### Phase 6: Base trainer optimization and `BEVFormerTrainer`

1. Refactor the generic `Trainer` additively.
   - Add an overridable DataLoader construction hook.
   - Add an overridable/recursive batch-to-device hook.
   - Preserve `model_module` as the DDP-safe model accessor.
   - Decouple scheduler timing from validation timing.
   - Keep current default behavior unchanged for existing projects.

2. Implement `BEVFormerTrainer(Trainer)`.
   - Use a custom detection/temporal `collate_fn`.
   - Accept dictionary batches rather than forcing `(X, y)`.
   - Construct historical BEV states under `torch.no_grad()`.
   - Run only the current target frame with the main differentiable graph.

3. Add configurable precision.
   - Support `fp32`, `fp16`, and optional `bf16`.
   - Use `fp16` autocast as the default laptop mode.
   - Keep geometry, projection, BEV warp coordinates, and Hungarian costs in
     `fp32`.
   - Use `GradScaler` only when appropriate.

4. Add gradient accumulation and clipping.
   - Separate micro-batch count from optimizer-step count.
   - Normalize loss before backward.
   - Unscale FP16 gradients before clipping.
   - Step optimizer/scaler only at accumulation boundaries.

5. Add detection-specific metric state and validation.
   - Track total, classification, box, and optional velocity losses separately.
   - Collect decoded detections by `sample_token`.
   - Do not reuse the generic fixed-array classification evaluation path.

6. Extend checkpointing.
   - Save/restore scaler state when enabled.
   - Save optimizer-step/global-step state.
   - Preserve scheduler state and interval semantics.
   - Preserve enough partial-epoch state for supported resumes.

7. Add resource logging.
   - Log peak allocated/reserved CUDA memory.
   - Log precision mode.
   - Log accumulation factor and effective batch size.
   - Log component losses, gradient norm, learning rate, and timing.

8. Bound checkpoint retention to protect SSD space.

### Phase 7: nuScenes evaluation and visual diagnostics

1. Export predictions in nuScenes-compatible format.
2. Evaluate clean model quality on the model-validation scene manifest.
3. Add BEV and camera-projection visualizations.
4. Check failure modes by distance, visibility, and class where practical.

### Phase 8: 180-scene training run

Only after Phases 1-7 pass:

1. freeze the selected scene manifests
2. train on the 180-scene training subset
3. tune only against the separate BEVFormer model-validation scenes
4. save the best clean baseline checkpoint
5. freeze the baseline architecture before beginning sanitization experiments

Do not use the later adversarial/sanitizer test partition for BEVFormer model
selection.

### Phase 9: Freeze the adversarial experiment and shared inference contract

1. Pin the completed checkpoint hash and saved configuration.
2. Persist the development/evaluation scene partition and smoke-test subset.
3. Refactor shared preprocessing and checkpoint loading without changing clean
   inference results.
4. Separate temporal candidate evaluation from state commitment.
5. Recompute clean reference metrics on each exact comparison subset.

### Phase 10: Pixel PGD and reproducible replay

1. Implement final-decoder classification PGD on one frame.
2. Verify budget projection, unchanged cameras, input gradients, and frozen model
   weights and buffers; compare against zero-budget and random-noise controls.
3. Add isolated-frame, burst, and continuous chronological generation.
4. Implement artifact serialization, provenance validation, and scene-level resume.
5. Compare iteration counts, budgets, and restarts on development scenes.
6. Add separately configured planar-center and orientation attack objectives.

Do not generate the full corpus before attack strength and replay equivalence
are established. Retain failed/ineffective attacks in reported coverage.

The full primary PGD evaluation completed generation and replay verification on
4,814 keyframes from 120 evaluation scenes. Frozen development-selected settings
use front-camera classification PGD, an RGB Linf budget of 5/255, step size
0.5/255, 80 iterations, one random start, and isolated clean temporal history.
Prepared-ego-box mAP is 0.283382 clean, 0.281008 with bounded random noise, and
0.080531 with PGD; these are not official full-validation NDS results. Replay
verified all saved predictions and exact aggregate metric agreement. Authoritative
reports are `metrics.json` and `replay_verification.json` under
`outputs/adversarial/bevformer_r50_epoch16/pgd-primary-phase10-20261011-evaluation/`.

### Phase 11: Single-frame patch attacks

1. Implement deterministic target selection and fixed projection-based masks.
2. Add classification and localization patch objectives using shared optimization
   and objective code.
3. Verify mask bounds, size conventions, clipping, and exact outside-mask identity.
4. Test single-camera and jointly optimized multi-camera patches.
5. Compare optimized, random-texture, and constant-color patches with equal masks.
6. Report target detection survival alongside localization errors and global mAP.

Steps 1-2 provide projection masks in `src/attacks/patch_geometry.py` and shared
classification/localization objectives plus masked optimization in
`src/attacks/patch.py`. Localization binds only the selected object's clean
query; classification retains the full-frame final classification loss. Patch
optimization reuses PGD with fixed spatial support and full `[0, 1]` RGB bounds.
Optimization defaults remain provisional until development-data calibration.

Step 3 verification covers all four planned scales, viewport edges, subpixel
rounding, full box rotations, and fixed-mask ownership during optimization.

Step 4 is implemented in `src/engine/patch_evaluation.py`, with CLI
`scripts/diagnose_patch.py` and default `configs/adversarial/patch.yaml`.
Enumerate non-cone clean-matched candidates before deterministic target selection.
The `front` policy requires front support only; `all_cameras` requires any view;
`paired` searches all candidates for front plus another view and pins that target
across both arms. Selection never uses attack outcomes. The explicit
`legacy_paired` policy preserves the historical first-front-target gate for old
configurations and reports. Every experiment rebuilds clean chronological history.
Independent textures are saved with masks; RGB replay is exact and replayed
detector outputs are checked. Every trial keeps
outside-mask pixels, model state, and committed temporal history unchanged.

Step 5 extends the same diagnostic with equal-mask random-texture and
constant-color controls through `build_patch_controls` in `src/attacks/patch.py`.
The random control uses one local seeded uniform RGB draw, shared across
objectives and overlapping camera support; with random starts it matches the
first optimizer initialization. No control is selected by its objective.
`patch.constant_color` in the existing YAML specifies RGB, defaulting to gray
`[0.5, 0.5, 0.5]`. Equal-mask comparisons apply within each camera arm, not
between front and joint arms with different total areas. The report retains
the optimized-arm keys and adds control artifacts, replay checks, and paired
objective differences.

Step 6 adds `evaluate_patch_scenes` and `summarize_patch_records` in
`src/engine/patch_evaluation.py`, reusing the diagnostic's frame execution.
Use `scripts/diagnose_patch.py --scenes ...` or the existing patch YAML's
optional `schedule.scenes` list. Omit `frame_indices` (or set it to null) for
complete scenes; explicit indices score only those frames while retaining all
preceding clean history. Trials never commit attacked memory. Frame seeds are
sample-token-derived and independent of execution order. Ineligible frames
remain clean in all arms; conditional target metrics use the declared policy's
eligible population and count disappearances explicitly. Pooled mAP uses all
scheduled predictions, not an average of frame/scene mAP. This is the existing
prepared-ego-box protocol, not official full-validation NDS. Each run writes
per-frame predictions, hashed report references, replayable eligible patches,
`metrics.json`, and `summary.csv`. Existing run directories are rejected;
resume is not yet supported. Keep full-scene coverage distinct from the small
explicit-frame checks, and do not interpret low attack eligibility as robustness.

### Phase 12: Temporal patches and the frozen evaluation corpus

1. Track patch targets by instance token and record visibility gaps.
2. Add framewise reoptimization and separately labeled persistent textures.
3. Exercise burst and continuous attacks with state committed only once per frame.
4. Freeze development-selected settings and generate the evaluation corpus.
5. Export synchronized clean/adversarial camera and BEV videos plus paired metrics.

### Phase 13: Sanitizer integration and adaptive evaluation

1. Implement the observation-processing interface and verify identity behavior.
2. Integrate the real sanitizer using only inference-available inputs.
3. Evaluate clean, adversarial, sanitized-adversarial, and sanitized-clean arms
   with independent temporal states and the same saved adversarial inputs.
4. Measure benign cost, attack recovery, and recovery after attack bursts.
5. Add attacks against the full defended pipeline before claiming adaptive
   white-box robustness.

Native-resolution attacks, joint sequence optimization, physical 3D patch
rendering, and broader universal-patch studies are later experiments. Do not
silently introduce them into the initial digital, causal threat model.

---

## Testing Expectations

Add tests for:

- scene split disjointness and reproducibility
- keyframe-only dataset loading
- six-camera synchronization
- temporal history boundaries
- intrinsic scaling after resize
- sensor/ego/global transform round trips
- 3D reference-point camera projection
- BEV metric/grid coordinate conversion
- FPN output scales and channel dimensions
- deformable sampling identity cases
- chunked vs. unchunked deformable attention
- spatial cross-attention shapes and gradients
- ego-motion BEV alignment
- first-frame temporal-attention behavior
- recurrent no-gradient historical BEV construction
- detection-head output shapes
- Hungarian matching edge cases
- empty-ground-truth loss behavior
- box encode/decode round trips
- base `Trainer` default behavior after hook refactoring
- BEVFormer custom `collate_fn` with variable-length targets
- recursive BEVFormer batch-to-device transfer
- mixed-precision forward/backward smoke test
- FP32 vs. mixed-precision deterministic forward sanity comparison
- geometry/projection dtype remains FP32 under mixed precision
- Hungarian matching costs remain FP32 under mixed precision
- FP16 `GradScaler` enable/disable behavior
- gradient accumulation optimizer-step count
- loss normalization across accumulation windows
- gradient clipping after FP16 unscale
- scheduler interval behavior for optimizer-step, epoch, and validation modes
- component-loss logging
- checkpoint save/resume including scaler and optimizer-step state
- checkpoint save/resume determinism where practical

For adversarial generation and sanitization evaluation, also test:

- zero-budget pixel attacks reproduce clean inputs and predictions
- finite input gradients with unchanged model parameters and BatchNorm buffers
- RGB bounds, per-camera `Linf` limits, and unchanged unselected cameras
- masked patch updates preserve all outside-mask pixels
- projection eligibility, clipping, linear-scale versus area accounting, and
  multi-view targeting without duplicate 3D annotations
- fixed localization associations and final decoded target-survival evaluation
- empty targets, absent eligible patches, ineffective attacks, and explicit
  handling of nonfinite objectives or gradients
- candidate iterations do not mutate history; selected frames commit once
- scene/gap resets and isolated, burst, and continuous state behavior
- instance tracking, visibility gaps, and persistent-texture replay
- serialization preserves perturbations, budgets, and evaluated predictions
- provenance mismatch rejection and deterministic resume without duplicate records
- identity sanitization reproduces unsanitized inputs, predictions, and metrics
- comparison arms have independent memory and identical evaluation sample sets
- sanitizers cannot access clean references, labels, or attack annotations
- metric thresholds remain independent of visualization thresholds
- paired metrics handle zero denominators and preserve missing NDS components
- synchronized camera/BEV visualizations and CPU CLI smoke tests

Before a large run, the model must be able to overfit a tiny sample set without
NaN/Inf loss and produce geometrically plausible boxes.

Run pytest from repo root with explicit import path:

- PowerShell: `$env:PYTHONPATH='.'; pytest tests/test_file.py`

---

## Additional Python Conventions

### Formatting and alignment

- Do not align equals signs.
- Do not put an unnecessary trailing comma after the final parameter,
  argument, collection element, or import name. This applies to definitions,
  calls, class instantiations, lists, tuples, dictionaries, sets, and imports,
  whether written on one line or multiple lines. Preserve commas only when
  required to retain syntax or meaning, such as a singleton tuple `(value,)`
  or a singleton tuple index `tensor[index,]`. Multiple-element tuples do not
  need a trailing comma.
- Use four-space indentation and ordinary spacing between tokens; do not
  enforce a fixed line-length limit. Wrap by logical structure and visual
  density, not solely to shorten a line. Keep readable expressions, messages,
  and short conditional assignments together rather than isolating individual
  integers or arguments.
- Keep simple `if` and `elif` conditions compact. When wrapping helps, use
  parentheses and break before each `and` or `or`, preserving logical grouping
  and keeping each individual comparison intact.
  Tensor masks use `&` and `|` with parenthesized comparisons; do not replace
  those operators with Python `and` and `or` during formatting.
- Function, method, and class definitions may keep their parameters on one
  line. If the parameter list is multiline, keep the opening parenthesis on
  the definition line, put every parameter on its own continuation line, and
  put the closing parenthesis on a separate line. This includes `self`, `cls`,
  class bases, and class keyword arguments; put `*` and `/` separators on their
  own lines too. Keep short tuples and other expressions within a parameter
  together; do not split their internal commas into separate parameters.
- Function calls and class instantiations may stay on one line. If a call
  is multiline, keep the opening parenthesis with the callable name, put every
  argument on its own continuation line, and put the closing parenthesis on
  a separate line. This applies even to short related arguments and keyword
  arguments. Keep nested tuples, shapes, and other individual argument
  expressions together when readable; their elements are not separate call
  arguments.
- Expand a crowded inner call without unnecessarily expanding a simple outer
  wrapper; `BEVFormer(ModelConfig(...))` may keep both opening calls together
  and close with `))`, with the inner arguments on separate lines. Wrapping
  an outer expression does not require recursively expanding readable nested
  calls, comprehensions, or small dictionaries.
- Keep calls with a few short arguments compact. Wrap calls with many arguments
  or long expressions rather than stretching the one-line allowance; use one
  argument per line and explicit keyword names when they clarify meaning.
  Use the actual callable parameter names. Readability, not a fixed character
  count, determines when to wrap.
- Keep shapes, coordinate tuples, and short matrix rows together. Expand larger
  collections by logical entry, without a trailing comma after the final element.
  Use one key/value pair per line for substantial dictionary records. Lists
  and tuples may group short related elements on a line; give longer expressions
  their own lines, as with compact CSV headers versus complex CSV values.
- For a multiline method chain, keep `.method(` attached to its receiver or
  the preceding call's closing `)` on the same line; do not start a new line
  with `.method`. Place arguments on the following indented line and the
  closing `)` on the next line. Apply this layout to the initial call too.
- Within a multiline chain, put each argument of a multiline call on its
  own continuation line, including short arguments. Do not add a trailing
  comma after the final argument. Continue the chain with `).next_method(`,
  using the same layout for its arguments.
  Argument-free calls such as `.clone()` may stay inline. Short chains that
  fit entirely on one line need not be expanded.
- When a conditional expression contains a crowded call, wrap that call first.
  A short `if ... else ...` suffix may remain attached to its closing parenthesis
  when readable. Do not split simple expressions or introduce temporary variables
  solely to meet a line-length threshold.
- Wrap long message strings with adjacent literals inside parentheses, without
  commas, and preserve spaces between fragments. Formatting must not change a
  string into a tuple or alter the resulting message or report schema.
- Short, related loop or conditional blocks may be grouped without blank lines
  between them, especially consecutive edge-case checks or guard clauses.
  Always leave one blank line after the final block in the group before the
  following statement, including a fallback `return`.
- Leave one blank line after a completed control-flow block (`if`, loops,
  `with`, `try`, or `match`) before a following statement at the same indentation.
  The grouped short-block exception above applies only between related blocks,
  never after the final block. Do not insert blank lines between a block and
  its continuation clauses (`elif`, `else`, `except`, or `finally`), or add
  trailing blank lines merely because a block ends its enclosing scope.

Examples of wrapping long conditions and function calls:

```python
if (
    images.ndim != 4
    or images.shape[1] != 3
    or images.shape[0] != expected_camera_count
):
    raise ValueError("Unexpected camera image dimensions.")

projection = project_ego_points(
    points_ego,
    camera_from_ego,
    camera_intrinsics,
    image_size=(image_height, image_width)
)
```

Example of a multiline method chain:

```python
matrix = (
    torch.eye(
        n=4,
        device=translation.device,
        dtype=torch.float32
    ).expand(*translation.shape[:-1], 4, 4).clone()
)
```

### Docstrings

- Do not add module-level docstrings or descriptive file-header docstrings.
  Start Python files with their imports (after any required interpreter or
  encoding directive); keep documentation on relevant classes and public APIs.
- In docstrings and user-facing messages, surround tensor/array shapes and
  inline variable references with one backtick on each side, for example
  `[B, T, C, H, W]` and `history_valid_mask`. Do not use double backticks or
  leave shapes unquoted. Apply this to interpolated shapes in error messages
  too. Keep NumPy-style parameter/type declarations unquoted.
- Do not add docstrings to Python files outside `src/`, including scripts
  and tests. This applies to module, class, and function docstrings.
- Inside `src/`, keep NumPy-style docstrings on major reusable classes such as
  trainers and their variants, models, datasets, and configuration objects,
  and on APIs intended for direct use from notebooks or scripts.
- Do not add docstrings to internal helpers, including functions or methods
  whose names start with a single `_`, nested implementation helpers, or
  internal-only functions even when their names have no underscore prefix.
  A public-looking name or package re-export alone does not require a docstring.
- Public entry points implemented through special methods, such as `__init__`,
  `__call__`, and `__getitem__`, may retain docstrings as part of a documented
  class interface. These are not private helpers merely because of their names.
- Put opening and closing triple-double-quote delimiters on separate lines.
  Start the description on the line after the opening delimiter, even for
  a one-line description.
- In NumPy-style parameter declarations, put one space before and after
  the colon: `param_name : Type`.
- Use annotation-style collection names in docstring parameter and return
  fields: `List[Dict]`, `Dict`, `Tuple[Tensor, Tensor]`, and `Sequence[str]`,
  rather than prose such as `list of dict` or `tuple of Tensor`. Keep scalar
  types such as `str`, `int`, and `float` lowercase. Include element types
  where useful and accurate.
- Express optional types and alternatives in docstrings using `, optional`
  and `or`: `List[Tensor], optional`, `Tensor or Tuple[Tensor]`, and
  `str or Path`. Combine them as `Callable or List[Callable], optional`.
  Use this notation in parameter and return fields instead of `Optional[...]`
  and `Union[...]`. Actual Python type annotations retain `Optional[...]`
  and `Union[...]`; this rule changes documentation notation only.
- Do not leave trailing spaces after closing docstring delimiters.
- In functions and methods, start the body immediately after the closing
  docstring delimiter, without a blank line. Leave one blank line after a
  class docstring before its attributes or methods.
- Use ordinary comments where an internal implementation needs explanation.

```python
"""
Description goes here.

Parameters
----------
param_name : Type
    Description.

Returns
-------
ReturnType
    Description.
"""
```

### Quotation rules

- Use single quotes for:
  - dictionary keys
  - stable internal identifiers
  - strict parameter values
  - configuration constants
  - file modes and encodings
- Use double quotes for:
  - error messages
  - print and log messages
  - user-facing text

### Naming

- Use `snake_case` for functions and variables, `PascalCase` for classes, and
  `UPPER_SNAKE_CASE` for constants. Prefer descriptive names.

### Typing rules

- Annotate parameters and return types.
- Do not inline type-annotate local variables inside function bodies.
- Prefer `typing` generics such as `List`, `Dict`, `Tuple`, and `Optional`.
- Prefer `Tensor` instead of `torch.Tensor`, so let's put Tensor in the statement
  `from torch import ...` along with other modules.

### Import conventions

- For imports across folders, import project symbols from the owning package
  namespace, not implementation filenames: use
  `from src.utils.data import open_board`, not
  `from src.utils.data.board_contract import open_board`.
- For imports from a module in the same folder, use its implementation filename
  directly. For example, in `src/attacks/patch_geometry.py`, use
  `from .localization import match_clean_targets`, not
  `from . import match_clean_targets`. Prefer relative imports inside `src/`.
  These rules also apply to scripts, tests, notebooks, and documentation examples.
- Direct imports from explicitly private modules whose filename starts with `_`
  are allowed, for example `from tests._http import request`. An underscore on
  the imported symbol alone does not make its source module private.
- Define package exports in `__init__.py`; implementation-module imports there
  establish the package API for cross-folder consumers. Within the import groups
  below, sort imports alphabetically by module. Within each statement, list
  constants first, then classes, then functions, sorting alphabetically within
  each category, ignoring case. Apply this symbol order to new and edited import
  statements, including package exports. Depart from this order only when
  required by a concrete dependency or initialization constraint, such as a
  circular import; document the reason beside the affected imports.
  Same-folder consumers import directly from the defining
  module; cross-folder consumers import from the owning package namespace.
  Do not rename modules solely to evade this rule.
- This rule governs repository modules, not third-party library APIs. Keep
  low-level dependencies acyclic; avoid dynamic imports as a workaround.
- Inspection score functions live in `src/utils/metrics.py` and are exported
  through `src.utils`. Do not reintroduce `inspection_scores.py` or a forwarding shim.
- Group related tests by behavior: region contracts/geometry, annotation
  persistence/API/migration, and local calibration/inspection. Reuse private
  helpers instead of importing another test module; preserve all test coverage.

- Group imports in this order:
  1. standard library
  2. third-party libraries other than PyTorch
  3. PyTorch imports in their own group to make the deep-learning dependency clear
  4. first-party or relative imports, with relative imports ordered by increasing
     depth (fewer leading `.` characters first)
- Separate each import group with a blank line.
- Expand crowded import symbol lists using parentheses and one symbol per line;
  keep short imports compact and preserve the applicable ordering rules.
- Preserve required initialization order, such as selecting a Matplotlib backend
  before importing pyplot. Keep deliberate deferred or type-checking imports
  where they are needed rather than moving them mechanically to module scope.
- Prioritize `import` before using `from` in each import groups.
- Use relative imports inside `src/` packages when practical.
- Use absolute `src...` imports in `tests/` and `scripts/`.
- Do not mutate `sys.path`.

### File organization

- Read `TASKS.md` at the start of every work session alongside this file. Maintain
  phase sub-plans, current status, and next actions there as work progresses;
  keep detailed measurements in experiment artifacts.
- After every work session, include a list of all files edited or added in the
  final response, alongside the usual summary and verification results.
- Update `AGENTS.md` for durable conventions, contracts, or plan changes, and
  `README.md` for repository-wide setup, interfaces, and workflows, not after
  every run. Keep detailed run results in their report artifacts; README is
  an onboarding guide, not an experiment log.
- Do not add incremental smoke-test, diagnostic, or development-run results
  or test-count snapshots to `AGENTS.md`. Keep those in run artifacts. Add a
  concise evaluation milestone only after the full evaluation, including replay
  verification, is complete.

- CLI entry points belong in `scripts/`.
- `scripts/` files are execution-only and must not be imported elsewhere.

### Experiment artifacts

- Treat `logs/` and `outputs/` as repository-relative directories.
- Use `outputs/` for visualizations, result tables, final diagnostic reports,
  and decoded prediction results intended for inspection.
- Create output directories only when writing artifacts, not during trainer
  initialization. Tests that export figures must use temporary output paths.
- Use YAML for reusable experiment configuration files consumed by scripts or
  jobs, including training in tmux, with named sections such as `data`, `model`,
  `loss`, and `train`. Notebooks declare parameters directly in their cells.
  JSON remains appropriate for scene manifests and resolved run snapshots.
- Store reusable YAML configuration files under `configs/`, grouped by experiment
  when useful. Masking JSON manifests, templates, and regional findings belong
  under `calibrations/`, as requested for this project. Do not put reusable inputs
  in `logs/setup` or a run's logging folder.
- Store training logs, checkpoints, model weights, resolved per-run configuration
  snapshots, manifest snapshots, environment records, and source provenance
  under `logs/`. Shared input configs and immutable run snapshots have different
  roles; retain run snapshots for reproducibility.
- Do not store Python scripts, source-code backups, or bytecode under `logs/`.
  Executable code belongs in `scripts/` or `src/`; use Git revisions and file
  hashes in JSON provenance instead of copying Python runners into log folders.
- Keep corresponding experiment names and run identifiers in both trees, and
  record the result directory in the run metadata. Resume from the run in
  `logs/`; do not mix resumable state into `outputs/`.

### Visualization helpers

- Public visualization functions display the completed figure with `plt.show()`
  by default. Close it afterward and return None so a notebook does not display
  the same figure twice through its final expression.
- Accept `savefig=None`. A supplied str or Path saves a PNG at 300 DPI before
  display; create its parent directory when necessary. Use `outputs/` for plots.
- Support `show=False` for composition, tests, and headless callers. Return the
  figure (or named figure dictionary) in that mode; the caller owns closing it.
  Composed helpers must not display incomplete nested figures.
- For multi-figure helpers, document how the supplied path generates filenames.
  `plot_model_batch` uses the path stem plus `_temporal_inputs`, `_camera_targets`,
  and `_bev_targets`, each with a `.png` extension.
- Leave explicit vertical space between camera rows so lower-row camera titles
  never overlap upper-row images. Account for figure headings in the layout.
- Keep BEV plots square with equal metric axis scales.

### Training notebooks

- Instantiate Config classes with explicit parameter values in notebook cells
  so readers can see the setup. Do not load experiment parameters from YAML;
  reserve YAML inputs for scripts and jobs. Persist resolved run snapshots
  through the trainer for reproducibility.
- Use the completed full run's model and data settings, including all 700
  official training scenes and 150 official validation scenes, by default.
  Notebooks retain single-process execution, an enabled progress bar, and
  disabled automatic trainer figure saving. Document the resulting
  effective-batch and scheduler-horizon differences from the two-GPU run.
  Do not silently reduce training dimensions or scene counts for
  demonstration convenience; synchronize Markdown and code configuration.
- Display results using a named variable as the final cell expression when
  practical, including named DataFrames or Series. Put independently useful
  outputs in separate cells when needed.
- Otherwise use `print()`, including for labeled status messages, multiple
  scalar results, or live training progress. Do not construct anonymous
  dictionaries or artificial summaries merely to avoid `print()`.
- Call visualization helpers directly; avoid redundant `display()`, `savefig()`,
  and `close()` boilerplate around helpers that already handle those operations.
- Keep logging/checkpoint artifacts in `logs/` and exported figures/result tables
  in `outputs/`. Do not execute notebooks merely to edit or statically check them.

### Test invocation

- Run pytest from repo root with `PYTHONPATH=.`
