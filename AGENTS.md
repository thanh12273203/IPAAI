# AGENTS.md - BEVFormer-Lite Project Contracts

## Project Status and Scope

Read this file and [TASKS.md](TASKS.md) at the start of each session. This file
defines durable contracts and conventions; TASKS records current status, artifact
identities and next actions. Use [README.md](README.md) for setup/workflows and
[REMEDIATION.md](docs/audits/REMEDIATION.md) for audit dispositions. Preserve
original run snapshots and historical audit reports.

This is a repository-owned, reduced BEVFormer-style camera-only 3D detector and
inference-time sanitization pipeline on nuScenes. It is a BEVFormer-Lite research
baseline, not an exact reproduction of the 2022 leaderboard model. Document
architectural departures and measure accuracy/memory rather than inferring them
from published ablations.

Keep the baseline task limited to 3D object detection; do not add map segmentation
before detection training is stable or add LiDAR as a baseline model input.

The scoped pipeline is complete: frozen epoch-16 detector, continuous
classification PGD, independent replay, Gaussian FlowPure training and paired
evaluation on 120 scenes / 4,814 frames. Four inference sigmas and three purifier
seeds are evaluated. No additional study is scheduled; detailed measurements and
portable statistics live in `outputs/sanitization/flowpure/cosine/final_report/`.

### Defaults versus the frozen experiment

| Setting | Original resource-conscious baseline | Frozen detector |
| --- | --- | --- |
| Backbone / width | Shared ResNet18 / 128 | Shared ResNet50 / 256 |
| BEV encoder / decoder layers | 1 / reduced 2–3-layer starting point | 6 / 6 |
| Images / BEV grid / queries | 450×800 / 100×100 / approximately 300 | 450×800 / 100×100 / 300 |
| Dataset | 180 train / 20 model-val scenes from official training split | 700 official train / 150 official validation scenes |
| Training | Laptop-oriented staged development | Completed 16 epochs |

Both use six synchronized cameras, multi-scale FPN (`1/16`, `1/32`, `1/64`),
approximately `[-51.2, 51.2]` meters on both BEV ground axes (1.024 m cells), and
up to three historical keyframes plus the current frame. `LIDAR_TOP` remains
auxiliary metadata, never a baseline detector input. The earlier proposed
ResNet50/three-encoder-layer/180–20 experiment is historical; it does not describe
the frozen checkpoint. Resolve architecture from the saved checkpoint contract,
not a mutable YAML or an earlier plan.

Retain the original defaults as configurable alternatives. The initial subset
protocol selects 200 complete official training scenes with a fixed seed and
splits them 180/20, leaving official validation untouched when practical. The
completed detector instead monitored all 150 official validation scenes. Their
30-development/120-evaluation partition is held out from sanitizer development,
not an untouched detector test set. Freeze that scene manifest before tuning;
tune attack and sanitizer settings only on development data. Preserve complete
chronological scenes, fixed smoke subsets and seeds; check overlap before using
nuScenes-mini.

## Implementation Ownership

Implement the core model, loss, training and attacks locally. Do not copy or wrap
BEVFormer/MMDetection3D/MMCV/OpenMMLab as the primary model. Allowed infrastructure
includes `nuscenes-devkit` for metadata/splits/evaluation, explicitly recorded
torchvision/pretrained weights, and SciPy assignment with local matching costs.
Prefer transparent PyTorch operations; optimize kernels only after correctness
and numerical agreement are established.

Keep all model files directly in `src/models/`, without backbone/neck/head
subdirectories. `BEVEncoder` and `BEVFormer` share `bevformer.py`. Reuse existing
geometry, transforms, matching, losses, metrics and renderers. Responsibilities:

| Location | Responsibility |
| --- | --- |
| `src/utils/data/` | nuScenes samples, splits, preprocessing, saved adversarial inputs |
| `src/utils/geometry/` | Coordinate frames, projection, BEV conversion and ego-motion alignment |
| `src/models/` | ResNet, image encoder/FPN, attention, BEVFormer/head and `flowpure.py` |
| `src/loss/` | Hungarian costs/assignment and detection losses |
| `src/configs/` | Validated data/model/train/attack/sanitizer settings |
| `src/engine/trainer.py` | Generic device/DDP, loaders, optimizer/scheduler, callbacks, logs/checkpoints |
| `src/engine/bevformer_trainer.py` | Detection batches, temporal training, precision, accumulation, validation |
| `src/engine/temporal.py` | Explicit candidate evaluation and state commitment |
| `src/engine/adversarial*.py` | Frozen identity, PGD generation/replay, development workflows/reporting |
| `src/engine/observation_processing.py` | Sanitizer interface and identity adapter |
| `src/engine/flowpure*.py` | Purifier training, runtime and evaluation |
| `src/engine/evaluator.py` | Shared checkpoint/data setup, detection evaluation and video exports |
| `src/attacks/` | PGD projection/restarts and final-decoder objectives |
| `src/utils/metrics.py`, `checkpointing.py`, `viz/` | Shared metrics, persistence and visualization |
| `scripts/` | Execution-only CLI entry points with explicit `parse_args()` / `main(...)` structure |

Entrypoints include `build_manifest.py`, `train.py`, `evaluate.py`,
`generate_adversarial.py`, `evaluate_robustness.py`, `train_flowpure.py` and
`report_flowpure.py`. Reusable data, geometry, loss and model logic belongs in
`src/`, not scripts. Keep configuration, loss, training and data concerns separate.

## Data and Geometry Contracts

- Use nuScenes v1.0 trainval annotated keyframes. Obtain sensor files from the
  annotated `sample` record; follow annotated samples for history, not arbitrary
  `sample_data.prev/next` chains into uninstalled non-keyframe sweeps. Fail loudly
  on missing required camera or `LIDAR_TOP` files.
- Each sample contains six synchronized RGB images, intrinsics/extrinsics, ego
  pose, annotations, current LiDAR path/token, and up to three earlier samples
  with poses and valid-history masks. Never cross scene boundaries or thin the
  dataset by dropping every few keyframes.
- Batches carry `images`, `camera_intrinsics`, `camera_extrinsics`, `ego_poses`,
  `history_valid_mask`, `targets`, `sample_tokens` and `scene_tokens`. Images use
  `[B, T, N_camera, 3, H, W]`, with `T <= 4` and six cameras. Targets retain variable
  object counts in lists/dictionaries; do not pad them for the generic trainer.
- Exclude annotations with zero combined LiDAR/radar points; retain radar-only
  boxes and a configuration switch for historical target comparisons. Sensor
  counts filter labels only, not model inputs.
- Resize deterministically with matching intrinsic scaling: for
  `sx=new_width/old_width`, `sy=new_height/old_height`, use
  `fx'=sx*fx`, `cx'=sx*cx`, `fy'=sy*fy`, `cy'=sy*cy`. Preserve this direct-scaling
  geometry for the frozen experiment; the AUD-006 pixel-center correction was
  declined. Do not silently alter preprocessing numerics.
- State every geometry tensor's coordinate frame. Keep camera, LiDAR, ego,
  global, BEV grid and normalized sampling coordinates distinct. Verify known
  points through sensor → ego → global → current ego → camera, including round
  trips, positive depth and image bounds, before changing spatial attention.

## Model and Loss Contracts

- Share one backbone across all cameras; camera views may be flattened into the
  batch and restored afterward. Expose intermediate features for a common-width
  FPN returning `List[Tensor]`, each `[B, N_camera, C, H_level, W_level]`. Preserve
  multi-scale features; do not introduce deformable backbone convolutions as the
  baseline. Record scratch versus pretrained initialization explicitly.
- Learn the BEV query grid. At each metric cell center, project a pillar of four
  configurable reference heights (initial range `[-5, 3]` m) into each camera.
  Aggregate only positive-depth, in-image hits across cameras, heights, levels,
  heads and local sampling offsets into one feature vector per BEV query.
- Use differentiable `grid_sample` sampling with trainable offsets/weights and
  explicit normalized-coordinate conventions. Mask invalid projections before
  aggregation. Support query chunks (e.g. 512/1,024), with chunked/unchunked
  equivalence. Chunk size is a memory parameter, not learned architecture. Do not
  substitute global attention for spatial cross-attention.
- Encoder order: temporal self-attention → residual/normalization → spatial
  cross-attention → residual/normalization → feed-forward → residual/normalization.
  Keep depth configurable and temporal attention in the primary baseline.
- Use a compact DETR-style head with configurable queries, decoder depth, width
  and heads. Default object-query initialization has standard deviation 1.0.
  The pretrained experiment uses two hidden layers in classification/regression
  branches. Encode nuScenes classes and metric center, dimensions and yaw, plus
  velocity only when supported. Keep the box representation consistent across
  targets, matching, losses, decoding and nuScenes export.
- Use one-to-one Hungarian assignment, sigmoid focal classification and L1
  regression of normalized box parameters; velocity loss is optional. Configure
  matching costs separately from loss weights and record both. Starting loss
  weights are classification 2.0 and box L1 0.25. Return named components such as
  `loss`, `loss_cls`, `loss_bbox` and optional `loss_velocity`.
- Handle valid empty-ground-truth frames. Reject NaN/Inf targets, invalid box
  dimensions/classes, unsupported empty tensors and inconsistent batch/query
  shapes. A different head, such as CenterPoint, defines a new model variant.

## Temporal, Training and Reproducibility Contracts

### Temporal execution

Training recurrently rebuilds up to three historical BEVs under `torch.no_grad()`
and differentiates only through the current frame and detection loss. Isolate
this path in a helper; retain historical autograd graphs only for an explicitly
different experiment. Align the prior BEV into current ego coordinates, testing
translation and yaw separately. Without history, use current query features.

Keep previous BEV input and current BEV output explicit. Validation/inference is
chronological single-frame execution carrying state within a scene. Reset on
each evaluation pass, scene boundary and sample-chain gap; reject repeated or
decreasing timestamps and scene revisits. Window validation is an explicitly
labeled overfit diagnostic. Architecture, target-filter or evaluation-protocol
changes require a fresh experiment, not silent checkpoint resume.

### Generic and detector trainers

Preserve the generic `Trainer` API/default behavior. It owns device/DDP setup,
configuration resolution, optimizer/scheduler/callback construction, run paths,
CSV logging, best-model selection and checkpoint management. Use small protected
hooks rather than copying it or adding detector-specific matching/geometry.
Keep `_build_dataloader(...)`, `_move_batch_to_device(...)` and `model_module`
as the loader, transfer and canonical unwrapped-model extension points.

`BEVFormerTrainer(Trainer)` uses `bevformer_collate_fn`, dictionary batches,
recursive tensor transfer (tokens/paths stay on CPU), temporal forward, AMP,
accumulation/clipping and detection validation. Matching, target encoding,
decoding and metric formulas remain in their owning modules. Evaluation decodes
metric boxes, selects confidence, converts nuScenes coordinates/results and
collects by sample token; do not reuse generic classification postprocessing or
concatenate variable detections into a fixed NumPy target array.

Separate physical `micro_step` from successful `optimizer_step`. Normalize loss
for gradient accumulation, update at full or final partial windows, and zero
gradients before a window and after its update, never after each micro-batch.
Use optimizer updates for update-based logs, validation/checkpoints and schedules.
Support scheduler intervals `optimizer_step`, `epoch` and `validation`;
`ReduceLROnPlateau` belongs to validation, while ordinary cosine/step schedules
must not advance merely because validation occurred.

### Precision and optimization

- Support `fp32`, `fp16` and supported `bf16`; use `torch.autocast`, not wholesale
  `model.half()`. Backbone/FPN, linear/attention/BEV and decoder/head operations
  may use autocast while parameters/optimizer state retain normal precision.
- Always construct intrinsics, extrinsics, poses, quaternions/rotations, metric
  references, transforms, perspective divisions, normalized sampling positions
  and BEV warp grids in FP32. Features sampled there may use mixed precision.
  Cast predictions and non-differentiable Hungarian costs to FP32 for matching.
  Accumulate logs/metrics in Python floats or FP32/FP64, not FP16 reductions.
- CUDA FP16 uses `torch.amp.GradScaler`: scale normalized loss before backward,
  unscale before clipping, then `scaler.step()` and `scaler.update()`. Disable
  scaling for FP32 and normally BF16. Save/restore scaler state.
- Laptop defaults target a 16 GB RTX 4090: physical batch one, FP16 AMP,
  accumulation and clipping, conservative Windows workers, pinned transfers
  where useful, bounded checkpoint retention and measured peak CUDA memory.
  Start pretrained experiments with accumulation eight until memory is measured.
- Detector optimization starts with AdamW and an explicit schedule. Establish LR
  stability for the actual architecture/effective batch. The pretrained recipe
  uses backbone LR multiplier 0.1, 500 successful-update linear warmup from one
  third of base LR, then cosine decay to ratio 0.001. Preserve the resolved
  horizon and advance only on successful updates.
- Cache selected pretrained weights in `logs/pretrained`; record architecture,
  weight identifier (e.g. `IMAGENET1K_V1`) and SHA256. Freeze pretrained BatchNorm
  running statistics while retaining trainable affine parameters.

Before a new large detector run, escalate from one-batch forward/backward to
overfitting 1–4 samples, one short scene, approximately ten scenes, then the
declared full subset. Resolve unexplained loss/geometry/memory/decoding failures
before proceeding. Compare deterministic FP32/mixed-precision forward values,
finite losses and FP32 geometry, run an AMP backward check, and measure peak
allocated/reserved CUDA memory.

### Logging and checkpoints

Log total/component losses, gradient norm, LR, validation metrics, precision,
effective batch, timing and peak memory. Persist model/data/optimizer/scheduler
configuration, interval/horizon, normalization, resolution, BEV range/grid,
FPN/encoder/head dimensions, initialization, precision, clipping/accumulation,
seeds and scene manifests. Keep best validation weights and bounded resumable
checkpoints with optimizer, scheduler, scaler and update state. Supported
mid-epoch resume also preserves micro-batch position and accumulated metrics.
Resume must not depend on hidden notebook state.

## Adversarial Generation and Sanitization Contracts

Reference: Xie et al., *On the Adversarial Robustness of Camera-based 3D Object
Detection*, [Sections 4–5](https://arxiv.org/pdf/2301.10766). This is a documented
adaptation, not an exact reproduction; its localization findings do not establish
robustness of this detector. Patch/localization attacks are retired and removed.
Classification PGD is the supported attack; ordinary localization metrics remain.

### Frozen identity and threat model

Use `pgd-continuous-evaluation-20261103-213437` as the primary corpus: 120 scenes /
4,814 frames, CAM_FRONT, RGB Linf epsilon `5/255`, step `0.5/255`, 80 updates, one
uniform random start, seed 42, FP32, full current-frame decoder gradients,
continuous adversarial history and zero clean warmup. Generation and independent
replay are complete; reuse saved attacks. Keep checkpoint SHA256 and model/data
contract fixed across all arms; never resolve a moving latest checkpoint.
Changing weights requires a new experiment and regenerated or explicitly labeled
transferred attacks. Preserve historical saved schemas and mixed provenance.

The attacker knows detector architecture/weights, preprocessing, calibration,
annotations and preceding observations. Modify RGB after deterministic resize
and before normalization, with budgets in `[0, 1]` RGB units. Keep labels,
identities, timestamps, calibration, poses and LiDAR unchanged. This is an
annotation-assisted digital attack, not demonstrated physical-world robustness.

Camera support is explicit: primary CAM_FRONT, optional six-camera joint stress
setting or recorded subsets. Joint attacks use one fused 3D objective and
independent perturbations per selected camera. Overlapping views share one 3D
annotation; gradients may affect several images. Never multiply the per-pixel
budget by camera count, silently choose the worst camera, or claim independent
view perturbations describe a consistent physical surface.

### Pixel PGD and temporal memory

Use untargeted projected gradient ascent on final-decoder sigmoid focal
classification with local Hungarian matching. Do not substitute softmax, sum
intermediate decoder losses by default, or differentiate through no-gradient
prediction decoding. For each candidate:

1. Forward raw outputs with preceding BEV held fixed and detached.
2. Compute assignment without gradients; evaluate the differentiable objective.
3. Obtain image-only gradients with `torch.autograd.grad`.
4. Apply sign ascent; project to both the Linf ball and RGB bounds, preserving
   unselected cameras exactly. Detach the updated input before the next iteration.

Select the highest-objective evaluated candidate across iterations/restarts,
including clean input. Freeze detector parameters and BatchNorm statistics in
evaluation mode; do not use an optimizer to update weights. Explicitly select
`decoder_gradient_policy='full'` for corrected current-frame reference
derivatives. Retain `detached` only for historical compatibility, and change run
identity when changing policy. Previous BEV always remains detached here.

Initial configurable PGD defaults (20 iterations, step `1/255`, epsilon `5/255`,
one restart, FP32) differ from the frozen 80-update corpus. Historical development
planning compared budgets 1/2/5/8 per 255, 10/20/50 iterations and one/three
restarts. Establish strength and replay equivalence on development data before
new full generation; finite-budget PGD is not proof of worst-case robustness.
Include bounded random noise controls, and record empty-target, ineffective and
nonfinite-failure statuses. Retain scheduled unsuccessful attacks in coverage;
fail or mark incomplete runs rather than dropping numerical failures.

Separate obtaining history, evaluating candidates and committing state. Do not
repeatedly call a no-gradient state-committing inference helper for optimization.
Candidates never mutate persistent memory; commit only the selected observation,
start fresh perturbations at the next timestamp and carry causal consequences
through BEV. No history gradients or future-frame access. Preserve scene/gap
resets, timestamp checks and explicit warmup/attack intervals.

- Continuous: attack every scheduled frame and commit attacked history; this is
  the active corpus protocol.
- Isolated-frame: optimize against and commit clean chronological history; retain
  as a counterfactual historical diagnostic only. Never relabel its perturbations
  or continuous replay of them as continuous attack generation.
- Burst: predetermined attacked interval surrounded by clean observations;
  recovery studies require separately approved development-frozen schedules.

### Four-arm comparison and purifier boundary

Evaluate clean → detector, saved PGD → detector, saved PGD → sanitizer → detector,
and clean → sanitizer → detector with identical checkpoint, samples/order,
filters, decoding and metrics. Each arm owns independent temporal state and
commits its own processed observations. Sanitized history cannot borrow clean
or attacked BEV. Preserve historical isolated clean-history comparisons under
their original labels. Reuse the same saved adversarial inputs across purifiers.

Keep sanitization outside detector training. Its interface may consume current
images, calibration, prior state and inference-available auxiliary sensors;
record any LiDAR use. Expose current/prior BEV, detections/features and auxiliary
paths as needed. Return processed observations, diagnostics and an explicit
memory-update decision. Do not hard-code a future trust coefficient `tau` into
training. Preserve the exact identity adapter and its input/prediction/state/
metric equivalence tests. Never expose clean references, labels, attack masks or
target identities to the deployed sanitizer.

The selected purifier is Gaussian FlowPure with a compact U-Net velocity model;
its frozen training/inference recipe is in TASKS and run snapshots. Sigma denotes
Gaussian standard deviation, not variance or PGD strength. Sigma 0.025 remains
development-selected; other held-out sigmas do not retroactively change selection.
Use paired, sample/camera/seed-keyed noise and independent processed histories.

Saved attacks target the bare detector. Report recovery against those attacks,
not adaptive defended robustness. Adaptive PGD/EOT is skipped by user request;
do not implement or schedule it without a new explicit request. Adaptive claims
would require attacking the full defended pipeline. Deterministic PGD-trained
purifiers, patch/localization work, burst recovery, native-resolution attacks,
joint sequence backpropagation and further architecture searches are unscheduled
or retired; do not revive them through historical plans.

### Metrics and artifacts

Report mAP/per-class AP, mATE/mASE/mAOE, detection coverage/target survival,
absolute/relative degradation, recovery, benign cost, runtime/memory and achieved
budget/attack coverage. Define denominators; recovery is unavailable when attack
degradation is zero. Recompute clean metrics on the exact paired subset. Keep
visualization confidence thresholds separate from metric decoding. Prefer
official nuScenes evaluation when applicable; label local prepared-box diagnostics
accurately. NDS/mAVE/mAAE are unavailable for this checkpoint: do not fabricate
velocity/attributes or call a reduced score NDS. Purifier-seed variation does not
establish scene-level uncertainty or certified/cross-attack robustness.

Keep nuScenes immutable and use these repository-relative artifact roots:

| Root | Contents |
| --- | --- |
| `configs/adversarial/` | Reusable `pgd.yaml` and `scenes.json` |
| `data/adversarial/<experiment>/<attack_id>/` | `manifest.json`, `records.jsonl`, `perturbations/<scene_token>/<sample_token>.npz` |
| `logs/adversarial/<experiment>/<run_id>/` | Resolved config, environment, source provenance and generation records |
| `outputs/adversarial/<experiment>/<run_id>/` | Metrics, replay certificates, per-class tables, predictions, figures and videos |
| `{logs,outputs}/sanitization/flowpure/` | Corresponding purifier run state and inspection results |

Store FP32 deltas for attacked cameras only; other deltas are implicit zeros.
Reconstruct against deterministic resized clean inputs and verify bounds and
prediction equivalence after serialization. JPEG/video are not canonical attack
artifacts. Record sample/camera tokens, image/checkpoint/preprocessing hashes,
configuration/seed/objective/protocol, predecessors, selected iteration/restart,
status and perturbation statistics. Retain small provenance/configuration records
and keep large artifacts out of Git. Calibration manifests belong in
`calibrations/`.

Benchmark storage and FP32 input-gradient memory before scaling: an uncompressed
450×800 RGB FP32 delta costs 4.32 MB per camera, 25.92 MB for six. Save selected
candidates only, use atomic writes, resume at scene boundaries by deterministic
regeneration, and reject duplicate records. Use one scene per worker and
distribute complete scenes across GPUs without DDP gradient synchronization.

## Phase Map and Verification

The original implementation order remains the dependency map, not a fresh queue:

| Phases | Scope and disposition |
| --- | --- |
| 1–3 | Data/splits/geometry → backbone/FPN → spatial BEV; implemented |
| 4–5 | Temporal BEV → detection head/matching/loss; implemented |
| 6–8 | Trainer/AMP/checkpoints → evaluation/diagnostics → detector training; completed with the larger frozen run |
| 9–10 | Frozen identity/partitions → classification PGD and replay; completed, historical isolated results retained |
| 11 | Patch/localization attacks; retired and removed |
| 12 | Continuous classification PGD and independent replay; completed, burst study deferred |
| 13 | Identity/real sanitizer → four-arm non-adaptive evaluation; scoped work complete, adaptive work skipped |

Keep the detached-gradient isolated corpus
`pgd-primary-phase10-20261011-evaluation` and corrected-gradient isolated corpus
`pgd-full-gradient-evaluation-20261024` under their recorded protocols. Their
`metrics.json` and `replay_verification.json` in the corresponding output roots
are authoritative; TASKS maps retained artifacts. AUD-001–005/RGB-range fixes
remain verified, AUD-006 was declined, and official metric parity/finite-budget
attack sufficiency remain documented limitations.

Preserve regression coverage for these behaviors when changing implementation:

- Data/geometry: deterministic disjoint splits, keyframe-only loading, six-camera
  synchronization/history boundaries, intrinsic scaling, frame round trips,
  reference projection and metric/grid conversion.
- Model/loss: FPN shapes, deformable identity and chunk equivalence, spatial
  gradients, translation/yaw alignment, first-frame behavior, no-gradient
  history, head shapes, matching edge cases, empty targets and box round trips.
- Training: base API compatibility, variable-target collation/recursive transfer,
  FP32/AMP agreement and backward, FP32 geometry/matching, scaler modes,
  accumulation counts/normalization, clipping after unscale, scheduler intervals,
  component logging and deterministic checkpoint resume including scaler/steps.
- Attacks/replay: zero-budget identity, finite input gradients with unchanged
  parameters/buffers, RGB/Linf bounds and unchanged cameras, failure statuses,
  non-mutating candidates/single commit, temporal protocols/resets, serialization
  prediction/budget parity, provenance rejection and duplicate-free resume.
- Sanitization/reporting: identity inputs/predictions/state/metrics, independent
  arm history and identical sample sets, inference input isolation, separate
  display/metric thresholds, zero denominators and missing NDS components.
- Integration/visualization: CPU CLI paths, synchronized camera/BEV panels,
  projected reference points, GT/prediction boxes and before/after ego alignment.
  Geometry visualizations are correctness tools, not optional presentation work.

Before any new large training run, overfit a tiny set with finite losses and
plausible boxes. Run pytest from the repository root with `PYTHONPATH=.`; on
PowerShell use `$env:PYTHONPATH='.'; pytest tests/test_file.py`.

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
  `from .pgd import projected_gradient_ascent`, not
  `from . import projected_gradient_ascent`. Prefer relative imports inside `src/`.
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

- Arrange six-camera visualization and video panels in two rows: front-left, front, front-right;
  then back-right, back, back-left. Use the shared `CAMERA_DISPLAY_ORDER`
  visualization constant; preserve the dataset's camera indexing and calibration.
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
- Use the shared detection-class palette for camera/BEV overlays and legends.
  GIF previews must reserve those class colors before quantizing backgrounds so
  thin bounding boxes retain the same class colors as their source videos.
- Prediction-only BEV/camera videos use solid outlines and class/confidence
  labels beside detections, matching PGD comparison videos. Omit the class-legend
  footer; retain solid/dashed distinction for ground-truth-versus-prediction views.
- Display BEV with ego forward (`+x`) upward and ego left (`+y`) to the left:
  horizontal `-ego y`, vertical `ego x`. Apply this presentation transform to
  boxes, headings, feature maps, alignment diagnostics and video panels, with
  matching axis labels and limits. Preserve model/data coordinate conventions.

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
