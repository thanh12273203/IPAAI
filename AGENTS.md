# AGENTS.md - BEVFormer-Lite Project Contracts

## Completed Project and Sources of Truth

Read this file at the start of each session. Use [README.md](README.md) for
setup, workflows, references and the completed comparison. Detailed measurements,
portable statistics and the checkpoint-derived architecture are in
`outputs/sanitization/flowpure/700train_50dev/final_report/` (100-scene
evaluation) and `outputs/sanitization/flowpure/700train_50dev/dev-full50-20261127-report/`
(full 50-scene development 4-sigma × 2/5/10-step sweep). Preserve original run
snapshots and experimental provenance; resolve identities from saved contracts,
not mutable presets.

This repository implements a reduced BEVFormer-style camera-only 3D detector
and Gaussian FlowPure inference-time sanitization on nuScenes. The scoped study
is complete: detector training, continuous classification PGD, independent
replay, purifier training, 50-scene development selection and 100-scene paired
evaluation. No additional training, attack study or architecture search is
scheduled. It is a repository-owned research baseline, not an exact reproduction
of the 2022 leaderboard architecture.

### Frozen experiment

| Component | Completed configuration |
| --- | --- |
| Detector | Epoch-16 ResNet50, width 256, six BEV encoder and six decoder layers, 300 queries |
| Inputs | Six 450×800 RGB cameras; up to three previous annotated keyframes |
| Features / BEV | FPN strides 16/32/64; 100×100 grid; x/y range `[-51.2, 51.2]` m |
| Detector data | 700 official training scenes (`28,130` frames); 50 development scenes (`2,011` frames) monitored |
| Detector training | Four GPUs, batch 1/GPU, accumulation 1 (global batch 4); 16 epochs / 112,488 updates (40 AMP skips) |
| Sanitizer partition | 50 development (`2,011` frames) / 100 evaluation (`4,008` frames) scenes from official validation |
| Primary PGD | CAM_FRONT, RGB Linf `5/255`, step `0.5/255`, 80 updates, one uniform random start, seed 42, FP32 |
| Temporal attack | Continuous attacked history, zero clean warmup, full current-frame decoder gradients; previous BEV detached |
| Purifier | Compact width-64 U-Net, multipliers `[1,2,2,4]`, two blocks/scale; ten epochs / 26,380 updates |
| Purifier training | Global batch 64 (4×4×4), Adam LR 2e-4 decaying to 5e-5; paired Gaussian flow matching (`sigma_max=0.3`) |
| Development sweep | Four sigmas 0.025/0.05/0.1/0.2 × 2/5/10 Euler steps × seeds 42/43/44; 50 dev scenes / 2,011 frames |
| Final evaluation | Two 2-step operating points (`sigma=0.05` & `sigma=0.025`) × seeds 42/43/44; 100 eval scenes / 4,008 frames |

Use `sigma=0.05` with `2` Euler steps (`configs/sanitization/flowpure_sigma005.yaml`)
as the fast qualifying configuration (`<= 10%` clean cost, `>= 75%` recovery on
development; `82.47%` recovery, `6.76%` clean cost, `905.3 ms` total on 100-scene
evaluation); `sigma=0.025` with `2` steps is the low-clean-cost comparison
(`58.35%` recovery, `2.78%` clean cost, `893.6 ms` total). Under raw development
mAP (`dev-full50-20261128-selection.json`), `sigma=0.05` at 5 steps led 2 steps
by `+0.0010` mAP at `2.1×` higher total latency (`1874.9 ms`). Preserve original
run snapshots and selection records. The 100 evaluation scenes form an internal
evaluation/test partition of official nuScenes validation with prior experimental
exposure, not the official nuScenes test set. Keep the scene partition fixed.

Canonical identities:

- Scene partition: `configs/nuscenes_official_trainval/partition.json` (seed 42;
  SHA256 `f376acf7bc56f0f1720faf204221740f1a9013b28d1873320fd17fec7913ef8c`);
  detector manifest: `configs/nuscenes_official_trainval/scenes.json`.
- Detector source: `logs/adversarial/bevformer_r50_700train_50dev/frozen/source.json`;
  checkpoint: `logs/bevformer_r50_700train_50dev/BEVFormer/checkpoints/20261122-024307-212330.pt`
  (SHA256 `920af9d1a26b79aa1b14d381596185d4f9dd25ae909ed31c7ae010eae39c11cd`);
  portable architecture: `final_report/frozen_detector.json` under the report root.
- Primary corpora: `pgd-continuous-development-20261126` (50 scenes / 2,011 frames)
  and `pgd-continuous-evaluation-20261126` (100 scenes / 4,008 frames;
  `records_sha256` `4125cb63e6e790a6a458c89741a4743d05c221f238650f24cc71ada4e06947e9`)
  under `{data,logs,outputs}/adversarial/bevformer_r50_700train_50dev/`.
- Purifier weights:
  `logs/sanitization/flowpure/700train_50dev/FlowVelocityUNet/best/pid2104340_20261126-040535.pt`
  (coalesced `best/` and `final/`).
  SHA256: `3adb4ec31368a0f9c5129afc21f4cc026d37d05f7e3532b366e62e4de4ae5fa9`.
- Controlled latency:
  `outputs/sanitization/flowpure/700train_50dev/controlled-latency-dev-20261126.json`.
- Development comparison & selection:
  `outputs/sanitization/flowpure/700train_50dev/dev-full50-20261127-comparison.json`
  and `outputs/sanitization/flowpure/700train_50dev/dev-full50-20261128-selection.json`.
- Final 100-scene comparison:
  `outputs/sanitization/flowpure/700train_50dev/eval-full100-20261129-comparison.json`.

Preserve complete chronological scenes and the frozen official scene partition.
Do not thin temporal sequences or silently substitute another dataset split.

## Implementation Ownership

Implement model, loss, training and attacks locally. Do not wrap BEVFormer,
MMDetection3D, MMCV or OpenMMLab as the primary model. Allowed infrastructure:
nuScenes devkit for metadata/evaluation, explicitly recorded pretrained weights,
and SciPy assignment with local matching costs. Prefer transparent PyTorch
operations; require numerical agreement before introducing optimized kernels.

Keep model files directly in `src/models/`; `BEVEncoder` and `BEVFormer` share
`bevformer.py`. Reuse existing components rather than parallel implementations:

| Location | Responsibility |
| --- | --- |
| `src/utils/data/`, `src/utils/geometry/` | Samples, splits, preprocessing, saved inputs, coordinate transforms |
| `src/models/`, `src/loss/`, `src/configs/` | Detector/purifier, objectives, validated settings |
| `src/engine/trainer.py` | Generic device/DDP, loader/transfer hooks, optimizer/scheduler, callbacks, logging/checkpoints |
| `src/engine/bevformer_trainer.py` | Detection-specific temporal training, precision, accumulation and validation |
| `src/engine/temporal.py` | Explicit candidate evaluation and state commitment |
| `src/engine/adversarial*.py`, `src/attacks/` | Frozen identity, classification PGD, generation/replay/reporting |
| `src/engine/observation_processing.py`, `src/engine/flowpure*.py` | Sanitizer boundary, identity adapter, purifier training/runtime/evaluation |
| `src/engine/evaluator.py`, `src/utils/metrics.py`, `checkpointing.py`, `viz/` | Shared evaluation, metrics, persistence and rendering |
| `scripts/` | Execution-only CLI entry points with `parse_args()` and explicit `main(...)` |

Keep reusable logic in `src/`, not scripts. Do not add LiDAR as a baseline model
input or introduce map segmentation as part of this completed detection study.

## Data, Geometry, Model and Loss Contracts

- Use nuScenes trainval annotated keyframes and all six synchronized cameras.
  Obtain sensor paths from annotated samples; build history through prior samples
  within the same scene, never arbitrary sensor sweeps. Fail on missing required
  camera or `LIDAR_TOP` files. LiDAR remains auxiliary metadata.
- Images use `[B, T, N_camera, 3, H, W]`, `T <= 4`, with intrinsics/extrinsics,
  ego poses, history masks, current annotations and sample/scene tokens. Preserve
  variable target counts as lists/dictionaries and CPU metadata during transfer.
- Exclude boxes with zero combined LiDAR/radar points and retain radar-only boxes.
  Sensor counts filter labels, not model inputs.
- Preserve deterministic direct intrinsic scaling: `fx/cx` by width ratio and
  `fy/cy` by height ratio. Do not introduce pixel-center corrections into the
  frozen experiment. Keep camera/LiDAR/ego/global/BEV/sampling frames explicit.
- Share one backbone across cameras. FPN levels share a width and return
  `List[Tensor]` shaped `[B, N_camera, C, H_level, W_level]`. Preserve multiscale
  features and record scratch/pretrained initialization and frozen BatchNorm policy.
- Project four configurable pillar heights at each learned BEV grid cell into
  cameras; aggregate positive-depth, in-image hits over views, heights, levels,
  heads and offsets. Use differentiable `grid_sample` with explicit coordinates,
  masks and chunk equivalence. Chunk size controls memory, not architecture.
- Encoder order remains temporal attention → residual/normalization → spatial
  attention → residual/normalization → FFN → residual/normalization. Preserve
  temporal attention; do not replace spatial attention with global attention.
- Keep DETR queries, decoder depth and heads configurable. Query initialization
  std is 1.0; pretrained prediction branches have two hidden layers. Keep class,
  center, dimensions and yaw conventions consistent through encoding, matching,
  losses and decoding. Velocity/attributes are unavailable for the frozen model.
- Use one-to-one assignment, sigmoid focal classification and L1 box regression,
  with separately configured matching costs and loss weights (2.0 classification
  / 0.25 box). Preserve the saved encoding and metric-center
  objective; do not change regression units when reading normalized targets.
  Return named loss components and handle valid empty-ground-truth frames.
- Reject nonfinite values, invalid dimensions/classes and incompatible shapes.
  A changed head, geometry, filtering or architecture defines a new experiment.

## Temporal Execution, Training and Persistence

Training rebuilds historical BEV under `torch.no_grad()` and differentiates only
through the current frame. Align previous BEV into current ego coordinates.
Without history, use current query features. Keep previous/current BEV explicit.
Chronological inference carries state within a scene and resets per evaluation,
scene boundary and sample-chain gap; reject non-increasing timestamps and scene
revisits. Window validation is an explicitly labeled overfit diagnostic.

Preserve the generic `Trainer` API and small loader/device-transfer hooks;
`model_module` is the canonical unwrapped accessor. `BEVFormerTrainer(Trainer)`
uses dictionary batches, recursive tensor transfer and detection evaluation.
Matching, target encoding, geometry and metric formulas stay in their own modules.
Do not force detections into generic fixed-array classification evaluation.

Separate micro-batches from successful optimizer updates. Normalize accumulated
loss, handle final partial windows, zero gradients at window boundaries, and
unscale before clipping. Update-based logging, checkpoints and schedules use
successful optimizer steps. Preserve scheduler intervals `optimizer_step`,
`epoch`, `validation`; plateau scheduling belongs to validation. Ordinary cosine
schedules must not advance just because validation ran or AMP skipped an update.

Use autocast FP16/BF16 where supported, not `model.half()`. Geometry, projection,
normalized sample/warp coordinates and matching costs remain FP32. CUDA FP16
uses GradScaler; save/restore it. Accumulate metrics in Python floats or FP32/FP64.
The pretrained detector recipe uses AdamW, backbone LR multiplier 0.1,
500-update warmup from one third of base LR, then cosine decay to ratio 0.001.
Preserve the resolved horizon on resume. Cache weights in `logs/pretrained` with
architecture, identifier and SHA256; freeze BatchNorm running statistics while
keeping affine parameters trainable.

Keep console logs compact and detailed diagnostics on disk. Persist model/data,
optimizer/scheduler, precision, accumulation/clipping, seeds, manifests and source
provenance. Retain best weights and bounded resumable state, including optimizer,
scheduler, scaler, successful steps and supported mid-epoch position/metrics.
Resume must not depend on notebook variables. Measure memory on the actual device;
resolve tiny-set, geometry, gradient and AMP failures before any new large run.

## Attack, Sanitizer and Reporting Contracts

Use the completed classification PGD corpus and fixed checkpoint for the paired
comparison. The camera-attack reference is Xie et al., *On the Adversarial
Robustness of Camera-based 3D Object Detection* (see README references); this
project is a documented adaptation. Attack resized RGB before normalization in
`[0, 1]` units. Preserve labels, identities, calibration, poses and LiDAR.
The primary corpus attacks CAM_FRONT only and preserves all other camera inputs.
The threat model is annotation-assisted and digital.

Optimize final-decoder sigmoid focal classification with local nondifferentiable
assignment. Freeze detector parameters and BatchNorm, hold prior BEV detached,
use image-only `torch.autograd.grad`, sign ascent and projection to both RGB and
Linf bounds. Preserve unselected cameras exactly and detach between iterations.
Select the highest-objective evaluated candidate, including clean input.
Use `decoder_gradient_policy='full'` for current-frame reference derivatives.

Candidates never commit temporal state. Commit only the selected observation,
start fresh perturbations next frame, and preserve causal attacked history.
No future frames or history gradients. Record unsuccessful, empty-target and
nonfinite statuses; never drop scheduled failures from coverage.

Compare clean, PGD, sanitized PGD and sanitized clean using identical checkpoint,
frames/order, targets, decoding and metrics. Every arm owns and commits its own
processed history. Sanitizers must not access clean references, annotations,
attack masks or target identities. Keep sanitization outside detector training,
and preserve the identity adapter and explicit memory-update decision.

The completed Gaussian flow recipe uses `x0=x1+0.3*z`,
`xt=(1-t)*x0+t*x1`, uniform time and MSE toward `x1-x0`.
Inference processes all six cameras with `y+sigma*z` at
`t=1-sigma/sigma_max`, 2/5/10 Euler intervals to 1 (2 steps in the deployed
preset), final-only RGB clamping, camera batch four, and FP32/TF32-off purifier
execution. Sigma is noise standard deviation, not variance or attack strength. Pair sample/camera/seed-keyed noise
across purified arms, with independent processed histories.

Report local prepared-box mAP/per-class AP, mATE/mASE/mAOE, target survival and
coverage, clean cost/recovery, timing/memory and achieved perturbation budget.
Keep display thresholds separate from metric decoding. Define denominators;
recovery is unavailable when attack degradation is zero. NDS/mAVE/mAAE and official
metric parity are unavailable; never fabricate components. Purifier-seed variation
is not scene-level uncertainty. Saved bare-detector attacks establish recovery,
not adaptive, physical, certified or cross-attack robustness or PGD convergence.

The evaluated scope is continuous CAM_FRONT classification PGD and Gaussian
FlowPure. Adaptive PGD/EOT is excluded by user request. Additional studies require
an explicit request; preserve existing run artifacts and their recorded protocols.

Keep nuScenes immutable. Store reusable attack settings in `configs/adversarial`,
FP32 selected-camera deltas/manifests/records in `data/adversarial`, run state in
`logs/adversarial`, and comparison metrics/media in `outputs/adversarial`.
Purifier state/results use `{logs,outputs}/sanitization/flowpure/`. Retain small
provenance records; do not treat JPEG/video as canonical adversarial data.
Record hashes, tokens, predecessors, policy, seed, selected candidate and status.
Use atomic writes, duplicate rejection, deterministic scene-boundary resume and
one complete scene per worker. Preserve serialized prediction/budget equivalence.

## Maintenance Checks

Preserve regression coverage for geometry and intrinsic scaling; synchronized
keyframe-only history; FPN/deformable shapes, gradients and chunk equivalence;
translation/yaw alignment; matching/empty targets; AMP, accumulation, scheduler
and checkpoint resume; candidate isolation and single state commitment; RGB/Linf
bounds; replay provenance; independent sanitizer histories; and paired metrics.
Keep CPU CLI and visualization coverage. Use real samples where feasible and
small synthetic cases for edge conditions. Test changes at their affected scope;
completed experiments need not be rerun for documentation edits.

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

- Read this file and the README at the start of every work session. Keep
  detailed measurements and experimental identities in their saved artifacts.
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
