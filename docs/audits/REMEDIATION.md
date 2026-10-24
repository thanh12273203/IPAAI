# Independent assessment and proposed remediation

## Scope and approval state

Assessment date: **2026-10-22**. Implementation checkout: `main` at
`ceafc604214871cffb7b873311390770d616710f`.

This document assesses all findings in [AUDIT_REPORT.md](AUDIT_REPORT.md)
against the current implementation, [AGENTS.md](../../AGENTS.md),
[TASKS.md](../../TASKS.md), frozen experiment metadata, and the primary sources
linked below. The initial assessment changed no production code, configuration,
checkpoint, experiment artifact, or running job. **The user subsequently approved
implementation of AUD-001 and subsequently AUD-002, followed by AUD-003 through
AUD-005 in that order.** AUD-001/AUD-002 were committed in `d6174e7`, and
AUD-003 through AUD-005 in `d883b3f`. Earlier implementation-time notes below
describe their pre-commit verification. On 2026-10-23 the user authorized the
clean-checkpoint gate, development-study freeze and resource benchmarks. These
preparation changes remain uncommitted. The user subsequently authorized the
initial calibration comparison, launched on 2026-10-24; longer schedules,
confirmation and replacement-corpus generation remain pending. The checkout SHA above identifies the assessment
baseline, not a remediation commit.

The original audit covered a dirty `debugging` checkout based on
`f1c8253fd4b6a62423f3914aa293bc313317717f`. Its complete dirty diff was not
archived. Findings were therefore checked against the current files rather than
assumed to apply from matching line numbers. Upstream branch URLs below identify
the source inspected for this assessment; they are not immutable upstream
snapshots or evidence that the upstream systems were executed.

The principal conclusions are:

- AUD-002 through AUD-005 are confirmed implementation defects with different
  activation conditions. No evidence establishes that they corrupted the frozen
  baseline or its reported attack results.
- AUD-001 is a confirmed limitation of the attack derivative. The decoder's
  training behavior follows the reference implementation. Its effect on attack
  strength must be measured before deciding how much regeneration is justified.
- AUD-006 remains a plausible convention discrepancy. AUD-007 through AUD-011
  describe intentional choices or reporting limitations; changing them to match
  a paper would generally change the experiment.
- AUD-012 and AUD-013 correctly identify limits of the available evidence.
  Inadequate attack optimization and failed fresh patch replay are **not**
  established outcomes. Neither finding should be promoted into such a claim.
- No finding is wholly incorrect as qualified in the audit. Broader readings
  such as “detector training is broken,” “patches have never been replayed,” or
  “all existing results are invalid” are unsupported.

## Finding register

Priorities describe execution order and claim restrictions, not new severity
ratings. **P1:** resolve before the affected scientific claim or training path
is used. **P2:** scoped infrastructure correction or verification. **P3:**
documentation or investigation; no immediate numerical change justified.
Implementation through AUD-005 has been authorized and completed for review.
Detailed corrections and regression requirements follow
the register.

| Finding ID | Assessment | Priority | Proposed correction | Required regression tests | Current status | Commit SHA |
| --- | --- | --- | --- | --- | --- | --- |
| AUD-001 | Confirmed attack-derivative limitation; intentional training detach | P1 | Explicit, output-equivalent attack gradient policy; measure strength | Directional derivatives, forward/state equality, real development comparison | Implemented and CPU verified; real clean/gradient gate and benchmarks passed; initial calibration comparison complete; broader strength confirmation pending | `d6174e7` |
| AUD-002 | Confirmed conditional checkpoint bug | P1 before restoring early stopping is enabled | Separate coherent latest state from best inference weights | Early-stop checkpoint and next-update equivalence | Implemented; CPU and two-rank Gloo verified | `d6174e7` |
| AUD-003 | Confirmed silent configuration loss | P2; before new configuration-dependent experiments | Reject unsupported options; record effective settings | Invalid-key failures and valid option round trips | Implemented; CPU and YAML/CLI regressions passed | `d883b3f` |
| AUD-004 | Confirmed subset identity/loading mismatch | P2 | Resolve nested selection without expanding its population | Direct/subset/nested loading and chronological identity | Implemented; CPU checkpoint, population, temporal and video regressions passed | `d883b3f` |
| AUD-005 | Confirmed generic DDP evaluation duplication | P2 | Count each evaluation sample once with safe synchronization | Two-rank versus single-rank metrics and population | Implemented; CPU and two-rank Gloo regressions passed | `d883b3f` |
| AUD-006 | Plausible but unverified calibration discrepancy; current rule intentional | P3 investigation | Establish coordinate convention before any versioned change | Raster landmarks through the full projection chain | Unverified on actual calibration; awaiting investigation approval | |
| AUD-007 | Intentional choice following official code rather than paper sum | P3 | Document source conflict; preserve mean | Existing separate-softmax/fixed-mean oracle | Assessed; no numerical fix proposed | |
| AUD-008 | Intentional architecture and experiment variants | P3 | Clarify historical defaults versus frozen experiment | Contract/configuration and geometry invariants | Assessed; no architecture change proposed | |
| AUD-009 | Intentional versioned loss; confirmed stale specification wording | P3 | Reconcile wording with metric-center objective | Metric-unit invariance and legacy-version rejection | Assessed; documentation correction awaiting approval | |
| AUD-010 | Intentional attack-protocol adaptations | P3 | Preserve precise objective/threat-model labels | Objective, association, support, and temporal-state oracles | Assessed; no objective replacement proposed | |
| AUD-011 | Intentional diagnostic metric protocol; official parity unverified | P3; P1 before official benchmark claims | Retain labels; separately establish official export/evaluation parity | Same-population official filtering/frame comparison | Assessed; numerical parity unmeasured | |
| AUD-012 | Plausible but unverified attack sufficiency; confirmed evidence gap | P1 before robustness interpretation | Development-only strength study after AUD-001 | Paired schedules/restarts, trajectories, controls and detection outcomes | Preparation complete; initial calibration comparison complete; schedule/restart study and confirmation pending | |
| AUD-013 | Fresh patch-corpus replay unverified; existing checks confirmed narrower | P2; required before claiming independent corpus replay | Fresh-process saved-patch inference and metric recomputation | Real replay plus corruption, state/reset and resume cases | Generation-time replay exists; independent patch replay pending | |

## Detailed assessments

### AUD-001 — Decoder reference detachment

**Evidence and interpretation.** In
[detection_head.py](../../src/models/detection_head.py),
`DetectionHead.forward` assigns `reference = center.detach()` after each layer.
Later predictions depend numerically on those centers, including through
sampling locations, while autograd omits that dependency. Frozen parameters
do not eliminate this input dependency. The
[official BEVFormer decoder](https://raw.githubusercontent.com/fundamentalvision/BEVFormer/master/projects/mmdet3d_plugin/bevformer/modules/decoder.py)
also detaches refined reference points. Reference conformity explains the
training choice; it does not establish a complete input derivative for attacks.

The current-tree CPU probe reproduced the audit's directional mismatch using
the actual decoder; see verification evidence below. This establishes truncation
in the tested multi-layer decoder, not a measured loss of attack strength on the
frozen six-camera model. The issue is separate from intentionally fixed historical
BEV, non-differentiable Hungarian assignment, and discrete target/mask selection.

**Proposed correction and files.** Add an explicit attack-only reference-gradient
policy in `src/models/detection_head.py`, routed through the model/inference and
attack configuration APIs that actually invoke it. Preserve default training
detachment, checkpoint tensor structure, weights, and forward values. Record the
policy in attack configuration, resolved provenance, and resume compatibility;
inspect `src/models/bevformer.py`, `src/configs/attack_config.py`,
`src/engine/adversarial_corpus.py`, and patch orchestration when implementing.
Do not silently reinterpret existing artifacts. Avoid a global monkeypatch or a
change keyed merely on `model.eval()`, which would also change unrelated callers.

**Required regression tests.** Extend `tests/test_model.py` and
`tests/test_adversarial.py`: multi-layer directional finite differences with
nonzero refinement weights, dropout disabled, several directions/step sizes,
and stable sampling/activation regions; equivalence of all forward outputs;
unchanged training behavior; unchanged parameters/buffers and no parameter
gradients. Then validate the actual current-image attack derivative and compare
both policies on predetermined development samples with equal seeds, budgets,
history, precision, targets, and masks. Measure runtime/memory too. Treat the
empirical comparison as an experiment, not a unit test requiring every sample
to improve. A full-gradient candidate need not win every nonconvex optimization.

#### Implementation and verification — 2026-10-22

Implemented in the isolated Git worktree `/tmp/ipaai-aud001`, based on
`e0a5481` (`docs: plan audit remediation`). The changes were subsequently
transferred to `/home/thanh/IPAAI` at the user's request. After an accidental
discard, the same implementation and tests were restored from that worktree on
2026-10-23 and verified again alongside AUD-002. Changes remain unstaged and
uncommitted. No experiment configuration or artifact was edited and no source-hash
check was bypassed. The legacy patch plan still requires its original source
snapshot at `e0a5481` for any restart. AUDIT_REPORT.md is unchanged.

The numerical correction is one conditional assignment in `DetectionHead.forward`:
retain `center` instead of `center.detach()` when explicitly requested.
The existing default remains detached. A per-call `detach_decoder_references`
argument routes through `BEVFormer.forward` and `TemporalBEVState.candidate`;
it does not mutate a shared model attribute or change the temporal-history policy.
No architecture, checkpoint parameter, training loss, or optimizer was changed.

`PGDConfig` and `PatchDiagnosticConfig` now validate and serialize
`decoder_gradient_policy`, accepting `detached` and `full`. Missing fields retain
the historical detached policy. Explicitly select `full` in a **new** experiment:

```yaml
# Pixel PGD: add to the existing attack mapping.
attack:
  decoder_gradient_policy: full

# Patch attacks: add to the existing optimization mapping instead.
optimization:
  decoder_gradient_policy: full
```

These are configuration fragments for the two separate YAML formats, not one
standalone runnable configuration. Existing reusable YAMLs were not edited.
PGD diagnostics, corpus generation, sweeps, and patch trials pass the selected
policy into the differentiable forward. Serialized configurations distinguish
the policies; patch frame reports also identify it explicitly. PGD resume/replay
rejects a policy mismatch. Patch calibration comparisons preserve the distinction,
and corpus preparation rejects a policy different from its calibration evidence.
Historical PGD manifests without the field still resolve to `detached`.
Pinned patch plans retain their existing source-hash restrictions; this change
does not authorize resuming an old plan against modified source files.

Regression coverage added or extended:

- The actual two-layer decoder matches independent directional finite differences
  with nonzero refinement weights at two step sizes and three directions. The
  same fixture exhibits a substantial mismatch under the legacy policy. Every
  returned forward tensor is exactly equal between policies; weights and buffers
  are unchanged and parameter gradients remain absent.
- A small, actual six-camera BEVFormer exercises the candidate-to-model-to-decoder
  route with previous temporal state. All cameras receive finite nonzero input
  gradients, the policies produce different input gradients with identical outputs,
  and a subsequent default call recovers the original gradient. Committed history,
  parameters, buffers and prior-input gradients remain unchanged.
- Existing training tests retain the default decoder detachment and historical
  no-gradient behavior. Configuration, PGD corpus/sweep, patch control/replay and
  calibration tests verify selection, provenance and mismatch rejection. Legacy
  manifests omitting the field remain replayable under the detached policy.

The new decoder regression was run before the implementation and failed because
the full-gradient API did not exist. After implementation it passed. A temporary
test-hook variable-name collision was fixed during test development; no production
failure remains in the completed relevant test runs.

Commands were run from `/tmp/ipaai-aud001` using
`/home/thanh/IPAAI/venv/bin/python -m pytest`, with `PYTHONPATH=.`,
`CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`,
`MPLCONFIGDIR=/tmp/ipaai-aud001-mpl`, and `-p no:cacheprovider`:

| Selection | Result |
| --- | --- |
| `tests/test_model.py tests/test_adversarial.py` | **113 passed, 3 skipped**, 26.83 seconds |
| `tests/test_trainer.py -k 'history_has_no_gradient or actual_bevformer_training_and_evaluation or chronological_validation or stream_rejects_reordering or mid_epoch_resume'` | **5 passed, 2 skipped, 55 deselected**, 76.21 seconds |
| `git diff --check` | Passed |

The five skipped cases require CUDA; tests deliberately did not compete with
active GPU jobs. The added tests are synthetic CPU regressions, including an
actual small BEVFormer, not attacks on the trained epoch-16 checkpoint.

**Remaining concern:** the code-level derivative defect is corrected for explicitly
selected `full` experiments, but attack-strength improvement and production GPU
memory/runtime cost on the frozen checkpoint have not been measured. Existing
corpora still use their recorded legacy policy and have not been regenerated.
That paired development comparison, followed by AUD-012's broader strength study,
remains separate empirical work; neither convergence nor stronger attacks are
claimed here. Further work on attack strength remains separate from the approved
AUD-002 checkpoint correction; neither finding has been committed.

#### Real-data preparation verification — 2026-10-23

Preparation uses `scripts/prepare_attack_study.py` and existing inference, PGD
sweep and patch evaluation APIs. No model, attack algorithm or frozen detector
weights were changed. The immutable study plan and reports are under
`outputs/adversarial/bevformer_r50_epoch16/audit-strength-preparation-20261023/`;
matching logs and saved observations use the same study name under `logs/` and
`data/adversarial/bevformer_r50_epoch16/`.

The plan pins revision `d883b3f`, all production Python source hashes and checkpoint
SHA256 `62771c91952ad4524107ab3e71d370b439202484152ac6dc5d11236a574fe4fb`.
`clean_gate.json` confirms all 6,019 validation tokens in order. On four selected
development observations, reconstructed chronological history reproduces the
historical decoded boxes, scores, classes and query IDs exactly. Detached/full
class logits, box predictions and BEV features are bitwise identical before the
attack. Model tensor versions are unchanged and parameter gradients remain unset.
This is a bounded prediction check, not a full clean-validation metric rerun.

On one real PGD observation, front-image gradient L2 norms are 1.43164 detached
and 1.50898 full; cosine agreement is 0.93571 and relative L2 difference is
0.37207. This demonstrates a real derivative difference without establishing
corpus-level attack strength. Six-step planar-center patch objectives on one
all-camera observation were 5.4391 detached versus 15.3969 full (clean 0.10814).
That single timing sample is illustrative only; both successful and weak
observations remain in the frozen broader study.

Both workers completed all 16 scheduled short trials (2/6 updates, both gradient
policies, PGD/front/all-camera/paired), totaling 144 gradient updates. The saved
`verification.json` checks 100 artifact hashes: four PGD deltas and 96 patch arms
(32 optimized, 64 controls). It verifies PGD serialization/budget flags and patch
generation-time RGB/prediction replay/support flags, matching target/placement,
clean history, seed, initial patch objective and identical controls between
policies. No independent fresh-process patch inference replay was performed.
Those report/hash checks were recorded by `logs/.../verify_preparation.py`,
whose Python copy was subsequently removed during the user-requested log cleanup.
The runner's CLI help, Python syntax and multiline-call/block-spacing checks
passed, as did `git diff --check`. No production module changed in this step;
the verification consists of the real-data runs and focused artifact checks,
not a new synthetic test matrix.

Peak allocated/reserved GPU memory was 6.77/7.16 GiB on RTX PRO 6000 Blackwell
Max-Q GPUs. Detailed timings and the longer-study estimate are described under
AUD-012. The originally loaded runner was archived as
`logs/.../runner-c7ddc9022d8f.py` and was subsequently removed during log cleanup;
its hash remains in the original provenance. The working script added estimation
and formatting.
A derived control-duration field originally looked for a nonexistent generic
control kind. The estimator reconstructs it from the authoritative
`random_texture`/`constant_color` arm reports, retaining the original value and
source reference in each correction. Raw arm reports and attacks are unchanged.

**Current status:** derivative correction and real-data preparation verified.
Broader paired strength, schedule sensitivity and confirmation remain pending.
Historical corpora retain their original labels; this check supplies no reason
to retrain the frozen detector. Preparation code/documentation is uncommitted.

### AUD-002 — Early stopping and checkpoint coherence

**Evidence and interpretation.**
[EarlyStopping.on_epoch_end](../../src/utils/callbacks.py) restores only model
weights. In [BEVFormerTrainer](../../src/engine/bevformer_trainer.py), callbacks
run during validation before the subsequent resumable checkpoint saves current
optimizer, scheduler, scaler, counters, and other state. The current-tree AdamW
probe reproduced older weights with step-2 optimizer state. This violates the
project's equivalent-resume requirement and the state requirements described in
[PyTorch checkpoint guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

The frozen [source contract](../../logs/adversarial/bevformer_r50_epoch16/frozen/source.json)
has `callbacks: null`. There is no basis to attribute this failure to that run.

**Proposed correction and files.** Coordinate `src/utils/callbacks.py`,
`src/engine/trainer.py`, and `src/engine/bevformer_trainer.py` so resumable latest
state is saved coherently before any weights-only restoration for returned
inference use. Keep the best inference checkpoint distinct. If restoring a best
training point is offered, restore its entire training state. Define explicit
resume handling of callback wait/stop state rather than accidentally stopping
immediately or silently resetting it. Preserve generic trainer compatibility.

**Required regression tests.** Extend `tests/test_trainer.py` with an actual
early-stop/save/reload lifecycle using nontrivial AdamW moments, scheduler,
counters, RNG and accumulation state. Compare the next update to a coherent
reference continuation. Include restoration disabled, normal continuation, and
distributed callback/stop synchronization; validate AMP scaler state on CUDA
where available. A callback-only test is insufficient to close this finding.

#### Implementation and verification — 2026-10-23

The correction is in the main checkout, uncommitted. `EarlyStopping.on_epoch_end`
now records the stop decision without restoring model weights. Its
`on_train_end` hook restores the retained best weights only after the training
loop has saved its coherent latest state. This uses the existing lifecycle in
both trainers; checkpoint ordering, architecture, optimization and checkpoint
format remain unchanged. `restore_best_weights=False` retains its behavior.

The generic Trainer provides two small protected helpers to mark a weights-only
restoration and reject subsequent training or resumable saves. Both trainer
implementations enforce that guard and clear it after a successful full checkpoint
load. This also prevents a caller from reintroducing the defect by calling
`save_checkpoint()` manually after training returned the best inference model.
Saving the returned model's weights alone for inference remains possible.

BEVFormer resume restores the saved callback stop/wait/best state. Calling
`train()` on a terminal early-stopped checkpoint performs no update. Continuing
deliberately requires loading the coherent checkpoint and explicitly clearing
`should_stop` and resetting `wait`; retaining the recorded best score/weights
preserves the prior selection baseline. The generic trainer's pre-existing
checkpoint format does not persist callback state; this correction does not
add that separate capability or claim equivalent callback resume for that format.

Production files changed for AUD-002:

- `src/utils/callbacks.py`: defer restoration to training end and document usage.
- `src/engine/trainer.py`: inference-only state guard, restore helper and load reset.
- `src/engine/bevformer_trainer.py`: enforce the guard, preserve terminal stop
  semantics and clear the guard on full resume.

`tests/test_trainer.py` adds actual train/save/load regressions with AdamW,
dropout, accumulation, optimizer-step scheduling and an enabled CPU GradScaler.
Both step-based and epoch-based validation reproduce the old mixed-age defect:
before the fix, saved scalar weights were `0.94949996` versus coherent
`0.90407264`, and `0.87078786` versus `0.80188632`, respectively. Both tests failed
at model-state equality before the production change and passed afterward.
They compare saved parameters, optimizer moments, scheduler/scaler state,
counters, epoch accumulators and RNG state; verify that returned best weights
remain distinct; reject later mixed-state saves/training; and compare the next
update after explicitly reopening patience against the coherent reference.

Additional coverage checks the generic trainer lifecycle and extends the existing
two-rank DDP regression to verify synchronized restoration, coherent checkpoint
loading, terminal-stop behavior and absence of a collective deadlock. Model and
adversarial tests also rerun the restored AUD-001 changes.

All commands ran from `/home/thanh/IPAAI` with `venv/bin/python -m pytest`,
`PYTHONPATH=.`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`,
`CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`,
`MPLCONFIGDIR=/tmp/ipaai-aud002-mpl`, and `-p no:cacheprovider`:

| Selection | Result |
| --- | --- |
| `tests/test_model.py tests/test_adversarial.py tests/test_trainer.py -k 'not ddp and not cli and not download'` | **167 passed, 8 skipped, 6 deselected**, 26.55 seconds |
| `tests/test_trainer.py -k 'ddp and gloo'` | **2 passed, 63 deselected**, 15.82 seconds |
| `git -c core.whitespace=cr-at-eol diff --check` | Passed; existing CRLF line endings retained in generic trainer/callback files |

The first sandboxed Gloo attempt could not resolve loopback and failed before
running distributed training. The CPU-only DDP cases then passed outside the
sandbox with local socket access. CUDA cases remain untested; the eight skips in
the main selection are CUDA-dependent. CLI/download tests were excluded.

**Status:** AUD-002's implementation defect is corrected and regression-verified,
pending user review and commit approval. Existing mixed-age checkpoints cannot
be repaired retroactively by this change. The frozen baseline had callbacks
disabled, and no trained checkpoint or experiment artifact was altered.

### AUD-003 — Silently discarded configuration options

**Evidence and interpretation.** Signature filtering in
[get_config.py](../../src/utils/get_config.py) silently drops unknown optimizer,
loss, scheduler, callback, and optimizer-wrapper arguments. `build_train_config`
also discards unknown fields explicitly. The scope is therefore broader than the
audit's optimizer example. A fresh probe constructed AdamW with
`weight_decya=0.2` and received effective `weight_decay=0.01`. No such typo has
been demonstrated in the frozen run.

**Proposed correction and files.** Validate options at their owning schema or
constructor and report the complete offending configuration path. Do not assume
that a superficial signature filter correctly handles inherited constructors or
supported `**kwargs`. Explicitly separate legitimate orchestration metadata,
such as parameter-group rules, from constructor arguments. Review
`scripts/train.py` and configuration resolution before making train-field
validation strict. Persist effective optimizer groups/settings alongside the
requested configuration. This is a local API/reproducibility defect; papers
cannot justify silently changing an experiment's requested settings.

**Required regression tests.** In `tests/test_trainer.py`, cover misspelled keys
for each affected factory and train configuration, supported constructor options,
YAML list-to-tuple conversion, legitimate wrapper/parameter-group metadata, and
constructors accepting validated extra options. Check resolved metadata matches
the constructed objects. Reject invalid settings before expensive startup.

#### Implementation and verification — 2026-10-23

Implemented on `debugging`, starting from
`725520c34c2296cc9928f10f7b93bd79ab596830`. No commit was created.

- Removed signature-based filtering from all five component factories in
  `src/utils/get_config.py`. Options reach the owning constructor unchanged,
  apart from the existing optimizer beta list-to-tuple conversion. Constructor
  `TypeError` becomes a contextual `ValueError`, retaining the original cause
  and identifying the component, registry name, kwargs location, and callback
  index where applicable. Inherited constructors and validated `**kwargs`
  forwarding remain supported. Requested optimizer mappings are not mutated.
- `build_train_config` now rejects unknown training fields rather than dropping
  them. Reviewed `scripts/train.py` and `BEVFormerExperiment.load`: that entry
  point already uses strict dataclass construction and keeps orchestration
  settings in separate sections; no script changes were needed.
- Added the resolved optimizer class and parameter-group options, excluding
  parameter tensors, to BEVFormer `environment.json`. This records defaults,
  beta values, effective group learning rates and scheduler-initialized values
  alongside the existing requested configuration. `resume_environment.json`
  records restored groups after checkpoint loading. Original run snapshots and
  the checkpoint comparison contract are unchanged. Generic trainer checkpoints
  already retain effective groups in `optimizer_state_dict`; no new generic
  logging format was introduced.

Regression evidence in `tests/test_trainer.py`:

- All six invalid-option cases failed before the correction because no exception
  was raised: loss, optimizer, wrapper, scheduler, callback, and train fields.
  The supported wrapper forwarding case also failed because `eps=1e-6` was
  silently replaced with AdamW's `1e-8` default. The metadata regression failed
  with missing `optimizer` metadata. All eight focused cases pass after the fix.
- Valid-option coverage checks inherited loss construction, beta conversion
  without input mutation, parameter-group LR multipliers, wrapper forwarding and
  downstream typo rejection, scheduler behavior, callbacks and train fields.
  The metadata test checks requested versus effective settings, optimizer
  defaults, resumed learning rates and preservation of the original snapshot.

Commands used with `PYTHONPATH=.`, `CUDA_VISIBLE_DEVICES=''`,
`PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and
`MPLCONFIGDIR=/tmp/ipaai-aud003-mpl`:

```bash
venv/bin/python -m pytest -q -p no:cacheprovider tests/test_trainer.py \
  -k 'config_factories or optimizer_metadata_records' --tb=short --show-capture=no
# 8 passed, 65 deselected
venv/bin/python -m pytest -q -p no:cacheprovider tests/test_trainer.py \
  -k 'not ddp and not cli and not download' --tb=short --show-capture=no
# 63 passed, 5 skipped, 5 deselected
venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_trainer.py::test_training_yaml_validation_and_cli --tb=short --show-capture=no
# 1 passed
```

The focused tests are included in the broader selection: **64 distinct tests
passed**, five CUDA tests skipped. No distributed or GPU execution was needed
for this factory/metadata correction. `git diff --check` passed.

**Limits.** Nested constructor options are validated during component
construction, before training updates; `--check-config` still checks experiment
schemas without instantiating components. It is not a full constructor preflight
before model/data loading. Custom constructors accepting `**kwargs` remain
responsible for validating their own supported extensions; the factories no
longer discard them. Historical artifacts were not rewritten, and this change
does not establish that the frozen baseline ever contained misspelled settings.
AUD-004 and AUD-005 were unimplemented at this verification point; AUD-004's
subsequent correction is recorded below. `AUDIT_REPORT.md` is unchanged.

### AUD-004 — Subset checkpoints cannot be loaded faithfully

**Evidence and interpretation.** `_dataset_identity` in
[bevformer_trainer.py](../../src/engine/bevformer_trainer.py) serializes a subset
as `{indices, dataset: ...}`. `load_bevformer_inference` in
[evaluator.py](../../src/engine/evaluator.py) directly indexes
`contract['val_dataset']['manifest']`. This is a concrete schema mismatch,
including for nested subsets. The frozen source uses direct `NuScenesDataset`
identities, so it does not activate this failure.

**Proposed correction and files.** Resolve nested identities and compose indices
against the saved base population. Validate selected tokens/order and retain
metadata needed by evaluation, visualizations, and attack loaders. A plain
`Subset` wrapper may not expose the dataset attributes those consumers need;
use an appropriate dataset view/helper in `src/utils/data/` if necessary.
Reject unsupported identities clearly. Preserve scene/gap resets and reject
invalid chronological order rather than silently sorting or expanding the data.

**Required regression tests.** Extend `tests/test_trainer.py` and
`tests/test_datasets.py`: real checkpoint serialization/loading for direct,
subset, and nested-subset identities; exact token/order equality; empty or
out-of-range selections; gaps, duplicates and reversed order; informative
rejection where unsupported. Verify consumers see the selected population.

#### Implementation and verification — 2026-10-23

Implemented after AUD-003 in the same working tree; no commit was created.

- Added `NuScenesDataset.from_identity` in the existing dataset module. It
  resolves nested subset indices from the innermost parent outward, checks each
  parent's bounds and preserves Python's valid negative-index semantics. It
  verifies the saved base population/order, length and target-filtering policy
  against the installed data before selecting samples.
- Existing identities do not record `split`. The loader identifies the base
  split from the first saved sample's scene membership, then verifies the entire
  reconstructed token sequence. This supports diagnostic validation subsets of
  training data without changing checkpoint serialization or resume contracts.
  Legacy direct manifest-only identities retain their validation-split behavior;
  subsets require saved base tokens so their indices have verifiable meaning.
- The returned dataset exposes exactly the selected tokens in saved order and
  keeps camera/LiDAR metadata, the original manifest, and original previous-frame
  links. It does not sort or expand the selected population. Duplicate samples,
  empty selections, invalid indices, decreasing timestamps, scene revisits and
  unsupported identities fail descriptively. Gaps remain valid and reset BEV.
- `load_bevformer_inference` uses this reconstruction before model construction.
  Video scene selection now considers only represented scenes, including those
  from a training-split diagnostic. This prevents the default scene choice from
  selecting an absent scene from the base manifest.
- Frozen attack experiment creation explicitly rejects subset identities: its
  existing contract requires the complete 700/150-scene baseline. Supporting
  subset diagnostic inference does not redefine that experiment population.

Regression evidence:

- Before the correction, three actual `BEVFormerTrainer.save_checkpoint` to
  `load_bevformer_inference` cases failed with `KeyError: 'manifest'`: simple
  subsets, nested subsets and a training-split subset. The direct case passed.
  All four now pass with exact token/order, image, sensor-path and previous-link
  comparisons. These use small real models and synthetic on-disk nuScenes
  fixtures; they are checkpoint round trips, not detector training experiments.
- Tests verify nested parent bounds, valid negative indices, malformed or
  mismatched identities, invalid chronological selections, actual temporal input
  carry/reset behavior and reset-output equality. A real MP4 export checks the
  represented training-split scene. The existing full-dataset inference and
  two video layouts remain covered. Frozen-experiment tests reject both training
  and validation subset identities before writing artifacts.

Commands used with `PYTHONPATH=.`, `CUDA_VISIBLE_DEVICES=''`,
`PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and
`MPLCONFIGDIR=/tmp/ipaai-aud004-mpl`:

```bash
venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_datasets.py tests/test_adversarial.py \
  -k 'inference_checkpoint_preserves_subset or inference_identity or shared_inference_loader or freezing_rejects_wrong_baseline' \
  --tb=short --show-capture=no
# 13 passed, 138 deselected
venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_datasets.py tests/test_trainer.py tests/test_adversarial.py \
  -k 'not ddp and not cli and not download' --tb=short --show-capture=no
# 204 passed, 5 skipped, 15 deselected
venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_datasets.py::test_video_evaluation_cli_uses_checkpoint_and_exports_synchronized_frames \
  --tb=short --show-capture=no
# 2 passed
```

The focused selection is included in the broader run: **206 distinct tests
passed**, five CUDA tests skipped. `git diff --check` passed. No GPU, distributed
job or real-data corpus was run; no checkpoint or historical artifact was
rewritten. `AUDIT_REPORT.md` is unchanged. AUD-005 was unimplemented at this
verification point; its subsequent correction is recorded below.

**Limits.** The loader still constructs and validates the base split before
selecting its subset, so all base-split keyframe files must be installed.
Nonchronological subsets are rejected rather than silently reordered, including
when a trainer previously sorted them during validation. The source dataset's
manifest and metadata remain available; `sample_tokens` and `len(dataset)` define
the selected population. The post-remediation checkpoint/attack-validation and
regeneration sequence is recorded in `TASKS.md`; no experiment was launched.

### AUD-005 — Padded generic distributed evaluation

**Evidence and interpretation.** [Trainer](../../src/engine/trainer.py) uses
`DistributedSampler` for evaluation and reduces all resulting observations.
[PyTorch's versioned sampler implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.13.0/torch/utils/data/distributed.py)
pads nondivisible populations by repeating indices. For three observations and
two ranks, the reproduced indices were `[0, 2]` and `[1, 0]`; values `[1, 0, 0]`
average to `0.5` instead of `1/3` under that reduction. BEVFormer overrides this
evaluation path; this is not evidence of duplicated frozen-baseline validation.

**Proposed correction and files.** Change generic evaluation partitioning and
aggregation in `src/engine/trainer.py` to include each intended sample once.
Prefer explicit sample identity and unpadded evaluation, or correctly synchronized
single-rank evaluation. Do not use `drop_last=True` as a fix. Unequal per-rank
iteration counts require care: DDP forward buffer broadcasts can deadlock even
when backward is absent. Synchronize model state and use an appropriate evaluation
forward path rather than only replacing the sampler. Leave training sampling
semantics intact.

**Required regression tests.** Add focused two-rank CPU/Gloo tests in
`tests/test_trainer.py`, comparing losses, metric inputs, sample counts, and
predictions with single-process evaluation. Include a nondivisible dataset,
fewer observations than ranks, deliberately unequal sample losses, and a model
with buffers. Assert termination and exact population equality, not only a
numerically convenient constant metric.

#### Implementation and verification — 2026-10-23

Implemented after AUD-004 in the same working tree; no commit was created.

- The generic trainer now assigns every validation/test sample to rank zero in
  dataset order, with empty evaluation samplers on other ranks. Its existing
  distributed training sampler is unchanged. This preserves single-process
  batching and metric-call behavior without padding or dropping observations.
- Before each generic evaluation pass, all ranks synchronize parameters and
  buffers from rank zero. Evaluation calls the unwrapped model, avoiding DDP
  forward buffer collectives when the other ranks have no evaluation batches.
  Existing scalar reductions deliver identical global metrics to every rank.
- Prediction collection excludes empty-rank arrays when concatenating. Rank
  zero returns the full ordered population; other ranks return empty arrays.
  An entirely empty evaluation dataset retains the existing zero-metric/empty
  array behavior. These semantics are documented in the generic trainer API.
- `BEVFormerTrainer` already overrides sampling and evaluation; its execution
  path was not changed. No model, loss, checkpoint or experiment setting changed.
  The generic trainer's existing CRLF line endings were preserved.

Regression evidence in `tests/test_trainer.py`:

- The new test compares actual two-rank CPU/Gloo evaluation with a single-process
  reference for three samples, one sample, and an empty evaluation dataset.
  It compares validation/test loss and metrics, exact metric inputs, target and
  prediction arrays, population counts and order, and rank-specific return values.
  The model has a registered buffer initialized differently on the two ranks;
  evaluation synchronizes it. Validation restores training mode, and a subsequent
  DDP backward/update verifies synchronized parameters and continued training.
- Before the fix, the three-sample case reported **38.25** loss and **5.75**
  mean absolute error instead of **29.6666666667** and **5.0**. Prediction
  collection also duplicated observations for both the three-sample and
  one-sample populations. The corrected integration test passes.
- The sandbox initially blocked Gloo initialization with
  `Cannot resolve 127.0.0.1 to a (local) address`. That was an environment failure
  before evaluation, not the defect reproduction. CPU/Gloo checks were rerun
  outside the sandbox with local sockets available; no GPUs were used.

Commands used with `PYTHONPATH=.`, `CUDA_VISIBLE_DEVICES=''`,
`PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and
`MPLCONFIGDIR=/tmp/ipaai-aud005-mpl`:

```bash
venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_trainer.py::test_generic_ddp_evaluation_matches_single_process \
  --tb=short --show-capture=no
# 1 passed after correction; included in the distributed selection below
venv/bin/python -m pytest -q -p no:cacheprovider tests/test_trainer.py \
  -k 'not ddp and not cli and not download' --tb=short --show-capture=no
# 63 passed, 5 skipped, 6 deselected
venv/bin/python -m pytest -q -p no:cacheprovider tests/test_trainer.py \
  -k 'generic_ddp or (ddp and gloo)' --tb=short --show-capture=no
# 3 passed, 71 deselected
```

**66 distinct tests passed**, including the existing two-rank BEVFormer update,
validation, checkpoint and resume checks. Five CUDA tests were skipped; NCCL
was not exercised. `git -c core.whitespace=cr-at-eol diff --check` passed.
`AUDIT_REPORT.md` and historical artifacts are unchanged.

**Tradeoff.** Generic evaluation now runs on one rank, so it does not gain
multi-rank inference throughput. All ranks must still participate in evaluation
for synchronization and reductions. Previously affected generic distributed
reports need evaluation again to correct their metrics; no evidence identifies
the frozen BEVFormer reports as affected by this finding.

### AUD-006 — Resize and pixel-center conventions

**Evidence and interpretation.** [transforms.py](../../src/utils/data/transforms.py)
scales intrinsic rows directly and uses bilinear resizing with
`align_corners=False`. [projection.py](../../src/utils/geometry/projection.py)
maps pixels to sampling coordinates using a half-pixel term. Under integer
pixel-center coordinates, the raster mapping is `s * (u + 0.5) - 0.5`, whereas
intrinsic scaling gives `s * u`. At half scale, this is a quarter-output-pixel
difference. The interpolation convention is documented in
[PyTorch's versioned functional implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.13.0/torch/nn/functional.py).

The conditional derivation is sound, but the practical nuScenes calibration
discrepancy has not been measured. Direct scaling is explicitly required by
AGENTS.md and documented in the preprocessor. Applying a half-pixel correction
without establishing the complete coordinate convention would be premature.

**Proposed correction and files.** First investigate; no numerical fix yet.
Use actual resize and projection functions with independent synthetic landmarks
and coordinate ramps, then inspect calibrated real observations. Include feature
sampling, not just a matrix identity. If a discrepancy warrants correction,
version the preprocessing/geometry contract in data configuration and update
`transforms.py`, `projection.py`, and their consumers consistently. Preserve the
frozen baseline's original preprocessing; do not apply the change to old results
as if it were metadata-only.

**Required regression tests.** Extend `tests/test_geometry.py` and
`tests/test_datasets.py` with identity, downsample, upsample and anisotropic scales,
interior/boundary landmarks, full camera transforms, and raster-to-feature
sampling checks. Document the coordinate convention and tolerance explicitly.

### AUD-007 — Temporal aggregation mean versus sum

**Evidence and interpretation.**
[TemporalSelfAttention](../../src/models/temporal_self_attention.py) requests
separate source normalization, and
[deformable_attention.py](../../src/models/deformable_attention.py) averages the
two source contributions. [BEVFormer Eq. 5](https://arxiv.org/html/2203.17270v2)
uses a sum; the [official temporal module](https://raw.githubusercontent.com/fundamentalvision/BEVFormer/master/projects/mmdet3d_plugin/bevformer/modules/temporal_self_attention.py)
uses `output.mean(-1)`. The recorded
`aligned_history_current_separate_softmax_mean` variant makes the choice explicit.

**Proposed correction and files.** Preserve the implementation. Clarify the
paper/code distinction in the relevant architecture documentation when approved.
A sum is a distinct ablation that changes residual-block scaling, not a repair
to the frozen checkpoint.

**Required regression tests.** Retain the existing
`test_temporal_source_softmax_is_independent_and_mean_is_fixed` in
`tests/test_model.py`; its independent two-source oracle is appropriate. Add
tests only if an approved alternative variant is implemented.

### AUD-008 — Architecture and completed experiment differ from the paper

**Evidence and interpretation.** The frozen source contract specifies ResNet50,
width 256, six encoder and six decoder layers, 300 queries, BEV `100 x 100`,
images `450 x 800`, and the official 700/150 scene split. It supersedes older
R18 and three-encoder-layer/180-20 plans for this experiment. Relevant definitions
are in [model_config.py](../../src/configs/model_config.py),
[fpn.py](../../src/models/fpn.py), [bevformer.py](../../src/models/bevformer.py),
and [projection.py](../../src/utils/geometry/projection.py).

Restricted FPN levels, summed row/column positional embeddings, query count,
input size, and omitted velocity make this a documented adaptation of the
[BEVFormer experiment](https://arxiv.org/html/2203.17270v2). Local pillar heights
are `[-4, -2, 0, 2]`; the
[reference encoder construction](https://raw.githubusercontent.com/fundamentalvision/BEVFormer/master/projects/mmdet3d_plugin/bevformer/modules/encoder.py)
with the stated height range gives approximately `[-4.5, -2.1667, 0.1667, 2.5]`.
These differences do not establish faulty geometry or expected accuracy loss.

**Proposed correction and files.** Clarify historical defaults and the completed
experiment in the existing AGENTS.md/README sections without a broad rewrite.
Keep `configs/train_BEVFormer.yaml`, model configuration and checkpoint provenance
consistent with their actual roles. Do not change architecture, pillar sampling
or weights to imitate a different published model. Such changes require a new
model variant and training experiment.

**Required regression tests.** Reuse model/data/checkpoint tests for saved/loaded
architecture, FPN shapes, pillar positions, selected pretrained identity/hash,
and scene manifest. Documentation-only clarification does not warrant a new
test matrix or rerunning training.

### AUD-009 — Metric-center loss versus stale normalized-loss wording

**Evidence and interpretation.** [LossConfig](../../src/configs/loss_config.py)
requires `metric_centers_v2`. [Hungarian matching](../../src/loss/hungarian_matcher.py)
and [detection loss](../../src/loss/detection_loss.py) consistently recover metric
center differences from normalized storage using range extents. Log dimensions
and sine/cosine yaw retain their declared representations. Historical handoff
material also identifies this change. The
[official box utility](https://raw.githubusercontent.com/fundamentalvision/BEVFormer/master/projects/mmdet3d_plugin/core/bbox/util.py)
retains metric centers despite its `normalize_bbox` name.

**Proposed correction and files.** Edit the older Matching and Loss Contract in
AGENTS.md to distinguish normalized storage from metric regression/assignment
units. Preserve version rejection, loss weights and checkpoint compatibility.
Changing the runtime loss back to normalized-center L1 would undo an intentional
objective choice and require fresh training.

**Required regression tests.** Retain or extend `tests/test_loss.py` to show
equal physical center errors give equal contributions under different encoding
ranges, with matching and training weights independently respected. Keep legacy
objective rejection in resume tests. Add only missing coverage.

### AUD-010 — Attack objective and threat-model adaptations

**Evidence and interpretation.**
[objectives.py](../../src/attacks/objectives.py) uses final-layer sigmoid focal
classification with Hungarian assignment. [localization.py](../../src/attacks/localization.py)
uses fixed clean associations with separate planar-center and wrap-safe orientation
objectives, including barrier symmetry. [patch.py](../../src/attacks/patch.py)
and [temporal.py](../../src/engine/temporal.py) implement the selected support
and history policies. The [attack paper, Sections 4.1–4.2](https://arxiv.org/html/2301.10766v2)
describes a classification objective and combined L1 localization/orientation/
velocity objective; its projected object-centered patch placement motivates
our geometry. These formulas are not identical to our objectives.

The authors' [PGD implementation](https://raw.githubusercontent.com/Daniel-xsy/BEV-Attack/master/mmdet_adv/projects/mmdet3d_plugin/attacks/attacker/pgd.py)
accepts a configured loss, and their
[patch implementation](https://raw.githubusercontent.com/Daniel-xsy/BEV-Attack/master/mmdet_adv/projects/mmdet3d_plugin/attacks/attacker/patch_attack.py)
uses projected image masks. This does not establish that every upstream run used
one universal loss, or that independent view textures form a physically consistent
patch. The local digital, annotation-assisted adaptation is explicitly authorized.

**Proposed correction and files.** Preserve objectives and controls; document
them precisely in experiment reports and existing adversarial documentation.
Distinguish all-six-camera optimization, target visibility, per-view texture,
isolated clean history, burst and continuous histories. Do not import paper
robustness conclusions as expected results. Any alternative loss or physical
patch is a separately versioned experiment.

**Required regression tests.** Retain the independent objective/gradient,
angle-wrap/barrier symmetry, clean association, replacement-query survival,
RGB/support bounds, and temporal candidate/commit tests in
`tests/test_adversarial.py`. AUD-001 requires additional gradient tests even
though these objective-level tests pass.

### AUD-011 — Diagnostic metrics versus official evaluation

**Evidence and interpretation.**
[NuScenesDetectionMetrics](../../src/utils/metrics.py) applies official matching,
AP and TP algorithms to prepared ego-frame boxes with class-range filtering.
The recorded protocol is `prepared_ego_boxes_with_class_range_filter`.
The [official algorithms](https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/master/python-sdk/nuscenes/eval/detection/algo.py)
are only part of official evaluation: the
[official loaders/filtering](https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/master/python-sdk/nuscenes/eval/common/loaders.py)
also establish ground-truth population, point filtering and bicycle-rack handling.
Global-frame evaluation and nonzero ego pitch/roll merit explicit parity checks.
No numerical official-versus-local difference was measured here.

**Proposed correction and files.** Retain truthful local labels and unavailable
NDS/mAVE/mAAE. For official benchmark claims, add or complete global-coordinate
export and full evaluator integration through `src/engine/evaluator.py`,
`src/utils/metrics.py`, and the existing evaluation entry point. Recompute clean
and attacked comparisons under the same new protocol. Do not fabricate missing
velocity/attributes to call an NDS complete; learned missing outputs would be
a separate model/training extension, outside immediate remediation.

**Required regression tests.** Extend `tests/test_metrics.py` with fixed exported
predictions evaluated on identical samples under official filtering. Include
zero-point and radar-only labels, bicycle racks, range boundaries, confidence
selection, and nonzero ego roll/pitch. Report protocol differences rather than
requiring historical local numbers to equal a changed evaluation population.

### AUD-012 — Calibration does not establish optimization convergence

**Evidence and interpretation.** `_finish_patch_calibration` in
[patch_calibration.py](../../src/engine/patch_calibration.py) requires an 80-step
mean gain no worse than 40 steps and positive margins over random/gray controls.
With matched initialization and best-so-far selection in
[pgd.py](../../src/attacks/pgd.py), the first condition is largely expected for
nested trajectories. The control margins remain useful evidence. The generated
decision already explicitly disclaims convergence; this is not an undisclosed
claim that the current code proves convergence. Current attack sufficiency
remains unverified, including for PGD; the calibration rule cited here is the
patch-specific one.

**Proposed correction and files.** After AUD-001, plan a bounded strength study
using `src/engine/patch_calibration.py`, `src/engine/patch_evaluation.py`, and
the existing PGD diagnostic/evaluation path. Predeclare development samples,
outcomes and stopping criteria before inspecting stronger results. Include
scenes where current attacks are weak, several step sizes, longer schedules
(for example 40/80/160/320), independent restarts, and both gradient policies.
Use a focused gradient-independent diagnostic where affordable; finite
differences diagnose derivatives but do not prove global attack optimality.
The exact compute budget must be estimated before a full sweep is scheduled.

Report paired objective trajectories, late improvements, restart wins, target
disappearance, survivor-only localization and pooled detection metrics separately.
Keep targets/masks fixed for optimizer comparisons and separate camera-policy
populations. Freeze the revised protocol before evaluation-corpus generation;
do not tune on the 120 evaluation scenes. That split is held out from sanitizer
development, not an untouched detector test set. Keep existing saved attacks as
evidence of measured degradation, with their original gradient/protocol labels.

**Required regression tests and experimental acceptance.** Reuse deterministic
candidate-selection and control tests; add result/provenance compatibility checks
for the new study. The substantive acceptance is real development evidence of
schedule/restart sensitivity under a predeclared practical tolerance. Report
remaining uncertainty; finite budgets cannot establish global convergence.
Do not create a large synthetic parameter matrix as a substitute.

#### Frozen study and resource gate — 2026-10-23

The preparation artifacts referenced under AUD-001 include an immutable
`plan.json`, `clean_gate.json`, two `benchmark-cuda-*.json` reports,
`verification.json` and `estimate.json`. Samples and criteria were frozen before
new gradient or attack results were inspected. Calibration and confirmation use
disjoint scenes entirely within the 30-scene development partition; the 120
held-out evaluation scenes were not used. Both pools have historical development
attack results, explicitly disclosed rather than called untouched data.

PGD selects eight calibration and four confirmation observations. Each patch
policy selects four calibration and two confirmation observations with exact
clean targets and placement references; one calibration observation per policy
is a preselected historically weak stratum. The plan fixes clean chronological
history, FP32, seed 42, epsilon 5/255 for PGD and patch scale 0.2. Existing
20-step PGD / 80-step patch schedules are compared under both gradient policies
first. Full-gradient calibration then compares 40/80 PGD and 160/320 patch
updates, half/base/double step sizes at the longest schedule and one/three
restarts, reusing the common baseline rather than a Cartesian sweep.

Practical acceptance thresholds are frozen: relative objective improvements
at most 1% median and 5% for any case; survivor center/orientation increases at
most 0.1 m / 0.02 rad; no new target disappearance; descriptive paired mAP drop
at most 0.005. Relative normalization uses `max(abs(reference), 0.001)`.
Apply these per objective and camera policy. Select the least costly recipe
within all thresholds of the strongest observed recipe, then confirm both on
reserved scenes. Threshold exceedance means unresolved sufficiency, not an
automatic larger search or a convergence claim.

The measured 2/6-step slopes, fixed overheads and clean-history cost estimate
44 study jobs and 100,640 gradient updates in the worst distinct confirmation
case. Including 30% time margin, generation is 42.61 GPU-hours and future fresh
replay is an additional estimated 2.79 GPU-hours: **45.41 GPU-hours total**, or
**33.04 wall hours** with the measured fixed two-worker assignment and stage
barriers. Calibration policy comparison, additional calibration and confirmation
estimate 2.04, 22.84 and 8.15 wall hours respectively. The original 480 PGD /
7,680 patch baseline work counts span both calibration and confirmation; their
confirmation portion is charged to the final stage. Estimated artifacts are
4.96 GiB with a 2x area-scaled storage margin.

The estimate is within the frozen 48 GPU-hour / 50 GiB caps, with limited time
headroom. One benchmark observation per camera policy and short schedules do
not establish sustained throughput under shared-cluster load. Recheck at the
first 20/80-step stage and stop for review if the remaining budget is inadequate.
Independent replay cost is an inference-based allowance: AUD-013 is still
unimplemented. The execution manifest bounds recipes and samples; implementing
the long-study orchestration and its staged decisions remains the next task.

**Current status:** preparation and its real-data verification are complete;
AUD-012 remains open. No longer calibration/confirmation run, final setting
selection, replacement corpus generation or detector retraining was started.

#### Initial calibration execution — 2026-10-24

Extended `scripts/prepare_attack_study.py` with `prepare-comparison`, `compare`
and `verify-comparison` commands. The execution snapshot is
`logs/adversarial/bevformer_r50_epoch16/audit-gradient-comparison-20261024/plan.json`,
with matching output/artifact directories. Its original `runner.py` snapshot was
subsequently removed during log cleanup; the recorded hash remains unchanged.
The preparation manifest and production sources remain unchanged.

Eight jobs compare detached/full gradients on the frozen calibration samples:
eight PGD observations per policy at 20 updates, and four observations per patch
camera policy at 80 updates for center/orientation objectives. Paired patches
include front and joint arms on the same object. Total work is 320 PGD plus
5,120 patch updates. Reserved confirmation observations are not included.
The run used tmux `audit-gradient` on GPUs 1 and 2 and completed all eight jobs.
It stopped after this stage; longer schedules require review of results and the
remaining budget.

Orchestration reuses the existing PGD sweep and patch evaluation paths, including
generation-time replay. The existing patch calibration verifier checks resolved
settings, clean-survey identity, targets, artifact hashes and recomputed metrics.
PGD verification checks the manifest/records, exact selected tokens, historical
clean predictions, perturbation budgets/hashes and recomputed metrics. Final
pairing checks initial objectives, seeds, history, fixed targets/masks and
identical controls. Partial attempts are preserved and completed jobs are verified
before reuse. Coordinator locking prevents concurrent execution; a worker
failure stops the other worker. The final report retains failed-attempt time and
updates the remaining GPU-hour projection without removing the original margin.

Verification before launch: the eight-job/5,440-update execution schedule and
resolved settings match the frozen calibration selection; a deliberately changed
plan is rejected before execution. CLI and syntax checks passed. Existing
`tests/test_adversarial.py` cases selected by
`patch_diagnostic_compares_and_replays_equal_mask_controls or
sweep_resume_verifies_saved_trials_and_only_generates_missing` passed:
**2 passed, 62 deselected**, 15.74 seconds. These CPU regressions validate the
reused execution paths; real-data completion remains a separate gate.
`logs/.../preflight.json` records the checks.

**Current status:** all eight initial calibration jobs and paired finalization
completed on their first attempts. GPU 1's queue took 30.18 minutes and GPU 2's
65.64 minutes; coordinator wall time was 65.90 minutes. Generation consumed
1.60 GPU-hours with no failed attempts. The revised full-study projection is
44.52 GPU-hours, within the 48 GPU-hour cap. On the eight PGD calibration frames,
clean diagnostic mAP was 0.205285, detached PGD 0.090577 and full PGD 0.080809.
This small paired result is not a convergence or held-out robustness claim.
Review `outputs/.../comparison.json` before longer schedules. AUD-001 empirical
confirmation, AUD-012 sufficiency and AUD-013 independent replay remain open.
No longer schedules, detector retraining or commits were started.

#### Scope and repository-layout review — 2026-10-24

Rechecked the attack contracts in AGENTS.md and README.md against the actual
PGD/patch optimizers, objective functions, decoder and temporal candidate path.
The correction preserves frozen detector weights/BatchNorm, image-only gradients,
RGB budgets, unmodified cameras/masks, final-layer classification loss, fixed
clean localization associations, and isolated clean history. `full` changes only
current-frame decoder reference derivatives, not forward predictions or training.
Six-camera fusion and the different patch camera-policy populations are intact.
README now distinguishes the explicit corrected-gradient option from historical
defaults; AGENTS records that distinction and the no-Python-in-logs convention.

The deviation was in validation scope and artifact organization. The original
44-job study projected 45.41 GPU-hours: 2.46 for PGD and 42.95 for patches,
including replay allowances. It is not a PGD corpus regeneration estimate.
The later 44.52 projection retained conservative timing floors rather than
reducing remaining costs when measured jobs were faster. The broad matrix is
now deferred; keep its immutable plan/results as historical evidence, not the
current execution commitment.

The actual frozen primary PGD corpus uses **80 iterations**, as recorded in
`configs/adversarial/frozen/pgd-primary-phase10-20261011/evaluation.yaml`.
The recent 20-step comparison used the development baseline, so it cannot stand
in for a direct corpus-setting comparison. Its late full-gradient objective gains
remain substantial. Patches show mixed detection outcomes: for example, paired
orientation joint-arm mAP was 0.3117 detached versus 0.3887 full on four frames,
while all-camera orientation mAP was 0.1890 detached versus 0.1431 full. Fixed
surrogate gains and detection degradation must continue to be reported separately.

The next focused check uses the same 12 preselected PGD observations at 80 updates,
full gradients, epsilon 5/255, step 0.5/255 and one random start. Historical
`half_80` records exist for all 12. Record/history hashes, detector identity, clean
predictions, source images, targets and perturbation hashes were verified against
the frozen selection. Reuse those detached records only if new-run clean/noise
predictions and initialization also match; no legacy regeneration is needed by
default. New work is 960 gradient updates, conservatively about **26 minutes on
one GPU**, including 30% margin and generation-time replay, excluding a separate
fresh replay pass. Estimate and evidence are in
`outputs/adversarial/bevformer_r50_epoch16/audit-gradient-comparison-20261024/scope_review.json`.
No new attack run was launched during this review.

Review the focused result before freezing a full-gradient PGD configuration and
separately estimating corpus regeneration/replay. The large patch matrix is not
a prerequisite for that PGD workstream. For patches, reuse existing 80-step
comparisons, confirm the preset on reserved development samples, and escalate
only specific unresolved optimization issues. AUD-012 remains open; reducing
scope does not establish convergence or silently satisfy the old thresholds.
Independent patch replay remains required before replacement patch generation.

Removed all four Python files from `logs/`, including the old calibration source
backup. Their paths/hashes are retained in `scope_review.json`; checkpoints,
attack artifacts and result reports were not deleted. The preparation script no
longer writes Python snapshots: new execution plans record the working script's
path/hash and Git revision. Historical plans retain their original provenance,
but removed archived entry points are unavailable. Do not bypass the exact-source
check to resume them with changed code. No source copies were relocated elsewhere.

#### Focused 80-step PGD launch — 2026-10-24

The user authorized the approximately 26-minute focused check and reserved the
full-corpus regeneration decision until afterward. Launched tmux `pgd-full-check`
on GPU 1 using existing `scripts.generate_adversarial sweep` and the new reusable
`configs/adversarial/pgd_full_gradient_check.yaml`. No production Python or attack
algorithm changed. The one `full_80` variant uses the frozen 12 observations,
80 iterations, epsilon 5/255, step 0.5/255, one random start and clean isolated
history (960 gradient updates). Calibration/confirmation identities are retained
in the resolved metadata for separate reporting.

Preflight verified exact scene/frame selection, settings, frozen production
source/checkpoint/partition hashes, historical clean observations and saved
legacy delta hashes. Execution metadata and code hashes are in
`logs/adversarial/bevformer_r50_epoch16/pgd-full-gradient-check-20261024-plan.json`;
no executable source is copied into logs. The run is generation-only with its
existing inline replay checks. Final paired review and any full-corpus decision
remain pending; no automatic regeneration is configured.

Completion observed during the authorized log cleanup: the focused sweep reports
`complete` with all 12 trials saved, including generation-time replay checks.
The legacy/full paired comparison and full-corpus decision remain pending.

The existing full corpus has 4,814 observations over 120 scenes and measures
29,046,234,077 bytes (27.05 GiB) including perturbation/noise archives and metadata.
This is a measured legacy size, not a guarantee of the replacement's compression.

### AUD-013 — Independent patch-corpus replay

**Evidence and interpretation.** `_evaluate_patch_frame` in
[patch_evaluation.py](../../src/engine/patch_evaluation.py) writes masks/textures,
reloads the NPZ, checks exact RGB equality, and compares original/replayed logits
and boxes using the same loaded model and clean temporal state. Decoded results
are taken from the replayed forward. This is real generation-time replay.

`_verify_scene_report` and `_finish_corpus` in
[patch_corpus.py](../../src/engine/patch_corpus.py) validate integrity/provenance,
saved flags, and aggregates; they do not reload the detector and re-infer the
completed corpus. Fresh patch-corpus inference is therefore unverified.
This finding must not be generalized to PGD:
[verify_adversarial_corpus](../../src/engine/adversarial_corpus.py) independently
loads inference state and replays chronological observations. A saved
[PGD verification report](../../outputs/adversarial/bevformer_r50_epoch16/pgd-primary-phase10-20261011-evaluation/replay_verification.json)
exists; it was not rerun as part of this assessment.

**Proposed correction and files.** Add a replay mode to the existing patch corpus
and CLI surface (`src/engine/patch_corpus.py`, `scripts/evaluate_patch.py`), reusing
loading, geometry, decoding and metric helpers. Avoid another parallel framework.
In a fresh process, reload frozen weights and saved masks/textures, reconstruct
chronological clean history, and infer all required clean/control/attacked arms
without optimization. Respect the isolated-frame contract: replaying a patched
frame must not contaminate subsequent clean history. Verify source hashes,
selection/support, prediction tolerances and both full/eligible pooled metrics.
Write a distinct verification report identifying exactly what was rerun.

**Required regression tests.** Extend `tests/test_adversarial.py` for corrupted
texture/mask/checkpoint identity, scene/gap resets, ineligible observations,
interrupted/resumed verification, and independently initialized temporal state.
Then run fresh inference over the actual completed patch corpus. Synthetic
round trips and saved booleans alone do not close the empirical gap. Fix and
record precision/tolerance policy before comparing outputs across environments.

## Dependencies and proposed execution sequence

1. **Preserve the current experiment; implement only after approval.** Retain
   checkpoint/data/configuration hashes and original artifacts. TASKS.md records
   Phase 11 Step 4 in progress, with source hashes pinned in its plan. Use an
   isolated checkout for approved changes while workers may still import code;
   do not edit the active plan or bypass resume hash checks. No restart, deletion,
   retraining or full corpus regeneration is proposed as an automatic consequence
   of this assessment.
2. **Address AUD-001 first in the attack workstream.** Establish forward equality
   and derivative correctness, then a small paired development measurement.
   Add explicit policy provenance before larger experiments. AUD-003 can be
   corrected independently and should precede experiments relying on new options;
   it is not a mathematical prerequisite for the decoder investigation.
3. **Address AUD-012 using the validated gradient policies.** This is the main
   scientific dependency: stronger calibration before deciding whether to freeze
   a revised attack and regenerate evaluation data. Changing gradient policy
   changes optimization, even when detector predictions for a fixed input are
   identical. Keep old and new experiments separate.
4. **Implement AUD-013 independently of attack regeneration.** Freshly replaying
   existing patches does not require AUD-001 or AUD-012 because replay contains
   no optimization. It can verify the legacy corpus as saved. A future regenerated
   corpus must pass its own replay. Independent replay is required before making
   that reproducibility claim or treating it as the verified sanitizer corpus.
5. **Fix AUD-002 before any training uses restoring early stopping.** This work
   is independent of frozen-model attack calibration. Preserve both generic and
   BEVFormer trainer lifecycle behavior; no frozen-baseline retraining is justified
   by its disabled callback path.
6. **Fix AUD-004 and AUD-005 as separate infrastructure changes.** AUD-004 becomes
   a prerequisite only for workflows actually loading subset checkpoints; it
   does not block the current direct-dataset replay. AUD-005 does not block the
   BEVFormer-specific evaluation path. Keep their regression tests focused.
7. **Resolve documentation conflicts and investigate AUD-006.** AUD-007 through
   AUD-010 mostly need accurate descriptions, including AUD-009's stale units.
   Any approved geometry/model/objective change requires explicit versioning and
   renewed comparisons; it must not be folded into the output-equivalent decoder
   change. If AUD-006 results in changed calibration, patch placements and clean
   baselines must be revalidated before affected attack comparisons.
8. **Gate official benchmark claims on AUD-011.** Local clean/attack comparisons
   can remain useful with honest labels. Official protocol integration is separate
   from attack strength and replay; if adopted, score every comparison arm under
   the same population and protocol. Do not compare a newly official clean score
   against an old local adversarial score.

Suggested implementation commits should remain cohesive: gradient policy and
tests; strict configuration; checkpoint lifecycle; fresh patch replay; subset
loading; generic DDP evaluation; targeted documentation. Experimental strength
reports are separate artifacts. Execution may follow these independent workstreams
without making all infrastructure fixes prerequisites for every experiment.
Update TASKS.md with the approved sequence, not with this assessment's proposal
as if approval had already been given.

## Verification performed for this assessment

Current code and contracts were inspected directly, including frozen metadata
showing callbacks disabled and direct train/validation dataset identities.
Primary-source comparisons were read from the publications and official code
linked beside the associated claims. No upstream implementation was executed.

A small CPU-only probe used the current repository APIs with CUDA hidden,
bytecode writes disabled, and the plotting cache redirected to `/tmp`:

| Probe | Newly observed result | Evidence limit |
| --- | --- | --- |
| Actual two-layer decoder, seed 29 | Direction 2 autograd `-5.05701e-5`; central differences `3.06964e-4`, `3.07957e-4`, `2.68221e-4` for steps `0.01`, `0.003`, `0.001` | Reproduces truncation using synthetic weights and BEV input; not a six-camera trained-checkpoint attack |
| Actual EarlyStopping with AdamW | Step-1 weight `0.02562993`; step-2 weight `-0.07439570`; callback restores `0.02562993` while optimizer step remains `2` | Callback/state probe plus checkpoint-order inspection; full trainer resume test still required |
| Actual optimizer factory | `weight_decya=0.2` silently produces `weight_decay=0.01` | Demonstrates silent filtering; no typo established in frozen run |
| Actual distributed samplers | Three samples/two ranks yield `[0, 2]` and `[1, 0]` | No distributed process group launched; integration test still required |

Decoder conditions were dimension 8, BEV `3 x 3`, two queries, two decoder layers,
two decoder heads, FFN dimension 16, dropout zero, evaluation mode and frozen
parameters. Final regression-layer weights were initialized with normal standard
deviation `0.25` to avoid the zero-initialized special case. Central differences
used the same gradient-enabled forward execution mode as autograd. Other tested
directions also disagreed; the sign reversal above is a concise example. FP32
cancellation at smaller steps limits numerical precision, not the static
dependency argument.

No notebooks, full test suite, GPU experiments, training, or corpus replay were
run. The audit's historical 293-test result is not a new test result for this
checkout. Proposed regression tests above are acceptance requirements, not
claims of completed remediation.
