# Independent remediation verification

## Latest review — RGB correction and active remediation scope, 2026-10-30

Independently tested local `main` commit
`4124fd8cea70059eb56f38d1dd10f3a254158613` and inspected the intervening parallel
PGD/retirement commit `b83d0be5e05ac48b55943b472b21dbb1282163da`.
The active `debugging` checkout remains at
`9c9da0afd882648dac9b4434855648e489aea8ec`; it is **not synchronized** with these
changes. Tests used the exact committed `main` source exported under `/tmp`.
The starting working tree was clean; no uncommitted implementation was tested.

| Finding / follow-up | Current verdict | Evidence and limit |
| --- | --- | --- |
| RGB-range follow-up | **Fully resolved for the reproduced CPU defect; high confidence** | Parent fails two new small-resolution bounds regressions; corrected code passes. In-range pixels, intrinsics and normalization gradients are preserved. |
| AUD-001 | Prior code-level correction remains resolved | Related CPU derivative and classification attack integration tests pass; model/decoder/temporal implementation is unchanged. Finite-budget empirical strength is distinct from derivative correctness. |
| AUD-002–AUD-005 | Prior scoped resolutions unchanged | Their corrected production modules are unchanged. A small real-data CPU accumulation/resume test passes; no new distributed run is claimed. |
| AUD-006 | **Known limitation; correction declined** | Frozen direct intrinsic scaling remains. Removed experimental geometry work is not pending integration. The RGB clamp does not correct pixel-center geometry. |
| AUD-007–AUD-010 | Intentional choices/documentation reconciliation unchanged | No new mathematical correction is claimed. |
| AUD-011 | **Official parity remains unverified** | Reported detection metrics remain prepared-box diagnostics; NDS/mAVE/mAAE are unavailable. |
| AUD-012 | **Partially addressed; convergence/sufficiency remains unverified** | Full-gradient classification corpus is selected by the user for sanitization. A completed finite-budget corpus does not establish convergence or worst-case robustness. |
| AUD-013 | **Retired with removed patch branch** | Retirement is not proof of historical patch replay or correction of its limitations. No patch integration remains in active scope. |

Corrected-tree tests: **218 passed, 3 skipped**, including five installed-nuScenes
CPU integration cases. All **4,814 saved perturbation hashes** match; independently
recomputed clean/noise/PGD metric reports exactly equal the saved reports. No new regression was established in the tested paths.
The detailed final review section records numerical oracles, negative controls,
source/artifact provenance, commands and untested boundaries. Earlier entries
below remain historical evidence for their own source states; current scope is
governed by the new remediation register. Original audit findings are unchanged.

## Review summary — Full-gradient study and AUD-012, 2026-10-24

On **2026-10-24**, independently inspected `main` commit
`7d217fb8f1393dc2dff48a403a589e509c1bb07b` (`address aud-012 and full gradient
policy`), its remediation notes and locally available experiment artifacts.
The commit changes no `src/` implementation or existing tests relative to
`d883b3f`. It adds study orchestration, a focused PGD configuration and
documentation/results. The commit title does **not** establish closure of AUD-012.

| Finding | Current verdict | Evidence/remaining limit |
| --- | --- | --- |
| AUD-001 | Code-level correction remains resolved; bounded empirical evidence now available | CPU derivative/integration regressions pass. Saved real-checkpoint comparisons have matching controls and inputs, but detection and objective outcomes are mixed. Full gradients do not guarantee stronger finite-budget attacks on every sample. |
| AUD-002–AUD-005 | Prior scoped resolution unchanged | Their production implementations and tests are byte-identical to the previously reviewed `d883b3f`; no new distributed verification was needed for this commit. |
| AUD-012 | **Partially addressed; remains open** | Preparation, initial calibration and focused 80-step PGD generation are complete. Independent aggregation verifies the recorded results. Significant late objective gains remain, and the deferred schedule/step-size/restart sensitivity study has not established sufficiency. |
| AUD-013 | **Unresolved evidence gap** | Artifact/hash and generation-time replay evidence survive; this review did not execute fresh detector inference from saved patches. |

The active branch is `debugging` at
`adde8be9c2011508eeef8de35b13a2bf9a52b88d`. The reviewed implementation came from
an isolated archive of `main`; branches were not synchronized. Only this file
was edited. The original audit, pre-existing remediation edits and experiment
artifacts were preserved. The final section records the new verification,
including the unavailable historical runner and the completed 80-step pairing.

## Review summary — AUD-003 through AUD-005, 2026-10-23

On **2026-10-23**, independently reviewed and tested local `main` commit
`d883b3f9162b527aad6574e99783622fa676b258` (`address aud-003 to aud-005`).
All three **Medium-severity confirmed bugs are fully resolved for the tested
paths**, with high confidence. Detailed evidence, negative controls and limits
appear in the final section of this report.

The active `debugging` checkout remains at
`725520c34c2296cc9928f10f7b93bd79ab596830`; its production code does **not** yet
contain these corrections. Verification used an exact archived copy of the
`main` commit under `/tmp`, not the active checkout's older implementation.
The pre-existing modified `REMEDIATION.md` matches that commit and was preserved.
No branch synchronization, staging, commit or merge was performed.

| Finding | Latest scoped verdict | Evidence |
| --- | --- | --- |
| AUD-001 | Fully resolved for previously tested implementation/integration paths | Synchronization follow-up below; related CPU regressions pass again on `d883b3f`. Frozen-checkpoint attack-strength impact remains unmeasured. |
| AUD-002 | Fully resolved for the identified checkpoint-lifecycle defect | Earlier review below; related CPU and two-rank Gloo regressions pass again on `d883b3f`. |
| AUD-003 | Fully resolved for constructor-option filtering and resolved optimizer metadata | Invalid-option rejection, supported-option preservation, analytic AdamW update and metadata/resume checks. |
| AUD-004 | Fully resolved for supported chronological NuScenes subset identities | Real checkpoint round trips, nested-index oracles, exact sample populations, temporal resets and video checks. |
| AUD-005 | Fully resolved for generic distributed evaluation padding | Two-rank versus single-process equality, explicit analytic metrics, exact prediction populations and continued DDP training. |

The earlier review records below remain historical evidence for their recorded
source states. In particular, their initial partial AUD-001 verdict and earlier
unsynchronized/staged states are superseded only as stated in the follow-up.
The original [AUDIT_REPORT.md](AUDIT_REPORT.md) findings remain unchanged.

## Review identity and verdicts

Review date: **2026-10-23**. This review examined the staged corrections and
working-tree implementation, rather than accepting the implementation agent's
reported results. [AUDIT_REPORT.md](AUDIT_REPORT.md) is unchanged.

| Provenance field | Value |
| --- | --- |
| Tested checkout | `/home/thanh/IPAAI`, branch `debugging` |
| Tested base commit / HEAD | `cfa294abc3bfc0ebd4c1641dea7a86e40e779b58` |
| Local `main` remediation commit | `d6174e7ded4e60b2adb3f4c8322a3cc2ec886c15` — `address aud-001 & aud-002` |
| Actual tested state | HEAD **plus the supplied staged changes**; no unstaged tracked differences at review start |
| Staged patch SHA256 | `5dd05e2d80dca5f90c795cc9da8fbe62bb0ade2cf1f4b9d50e336f75db9a86b8` |
| Patch fingerprint method | SHA256 of the bytes returned by `git diff --cached --binary` |
| Verification environment | Python 3.12, PyTorch `2.13.0+cu130`, CPU; CUDA hidden |
| Repository files changed by reviewer | This verification report only |

HEAD alone does not contain the tested fixes. The source commit on local `main`
is recorded to identify their origin, not to claim the complete `main` tree was
tested. No fetch, checkout, synchronization, commit, merge, or index modification
was performed by the reviewer.

| Finding | Verdict for the supplied working tree | Scope |
| --- | --- | --- |
| **AUD-001** | **Partially resolved** | The explicit `full` decoder derivative is mathematically corrected and numerically verified. Default/legacy detachment is deliberately preserved. Patch-corpus integration in the supplied tree is incomplete and its regression fails. Frozen-checkpoint attack-strength/resource measurements remain unperformed. |
| **AUD-002** | **Fully resolved for the identified checkpoint-lifecycle defect** | The reviewed CPU and two-rank Gloo paths save coherent training state before best-weight restoration and reject subsequent mixed-state saves/training. CUDA-specific execution remains untested; old defective checkpoints are not repaired. |

The AUD-001 integration failure is **not evidence that the new conditional
derivative is wrong**. Its code-level mathematical correction passes. Conversely,
passing that numerical test is insufficient to approve the supplied patch
workflow as an integrated correction.

## Synchronization check performed before review

The current commit and synchronization qualification were reported before the
substantive review. Direct comparisons against local `main` established:

- The decoder, model, temporal-state adapter, attack configurations, PGD corpus
  and sweep routing, trainers, callbacks, `patch_corpus.py`, model/trainer tests,
  and `REMEDIATION.md` match `d6174e7` exactly.
- The staged gradient-policy edits in `patch_evaluation.py` are present, but
  other changes required by `main`'s patch corpus are missing: explicit objective
  schedules, their validation, propagation, provenance, and summary handling.
- `src/engine/__init__.py` lacks `main`'s public patch-corpus exports.
- `tests/test_adversarial.py` otherwise matches `main`, but omits its `Sequence`
  import while retaining a nested function annotation that uses it.
- `scripts/evaluate_patch.py` exists on `main` but is absent here. Other
  configuration/notebook/log/TASKS differences also exist; this is not a full
  `main` synchronization.

Therefore the relevant numerical/checkpoint fixes **have been synchronized**,
but their complete surrounding patch integration **has not**. The supplied
staged state is internally inconsistent. `REMEDIATION.md` still describes fixes
as uncommitted; the authoritative local Git evidence now identifies `d6174e7`
on `main`. That document was read as implementation evidence, not treated as a
current Git-status authority.

## AUD-001 — Mathematical and implementation verification

### Original issue and independent expectation

The original finding concerns the derivative of a fixed detector's current-input
forward mapping. It does not assert that reference-style BEVFormer training is
wrong. The [official BEVFormer decoder](https://raw.githubusercontent.com/fundamentalvision/BEVFormer/master/projects/mmdet3d_plugin/bevformer/modules/decoder.py)
refines reference points and then detaches them. Keeping that default preserves
the training convention. PGD uses an input-loss gradient, as described in the
[attack paper, Section 4.1](https://arxiv.org/html/2301.10766v2); a stop-gradient
inside a numerically input-dependent refinement omits a chain-rule term.

For an unsaturated refinement

```text
r_l(x) = sigmoid(logit(r_(l-1)(x)) + delta_l(x))
```

the total input derivative contains both the derivative through the previous
reference and the derivative through the new offset. Decoder content also
depends on previous reference coordinates through deformable sampling. Merely
freezing parameters does not remove either input dependency. The local clamping
operation has its own ordinary piecewise derivative; the corrected path must
retain that operation, not substitute a different forward function.

The scalar check `r1 = sigmoid(x); r2 = sigmoid(logit(r1) + x)` gives forward
mapping `sigmoid(2*x)`. Detaching `r1` omits half its derivative. The correction
must restore this dependency without changing numerical forward values.

Previous-frame memory, discrete target selection, and Hungarian assignment
remain outside this derivative under the declared causal attack protocol. The
word `full` here refers to current-frame decoder reference derivatives, not
backpropagation through an entire temporal sequence or through discrete matching.

### Corrected implementation inspected

Relevant current locations:

| File/function | Reviewed behavior |
| --- | --- |
| `src/models/detection_head.py:91`, `DetectionHead.forward`; line 145 | `reference = center.detach() if detach_references else center` |
| `src/models/bevformer.py`, `BEVFormer.forward` | Per-call `detach_decoder_references` routes into the head; default is true |
| `src/engine/temporal.py:92`, `TemporalBEVState.candidate` | Routes the flag while preserving fixed, detached preceding state |
| `src/configs/attack_config.py`, `PGDConfig`, `PatchDiagnosticConfig` | Validated/serialized `decoder_gradient_policy`: `detached` or `full`; omitted fields retain historical `detached` |
| `src/engine/adversarial_corpus.py`, `_candidate`, `_generate_scenes`, `run_pgd_diagnostic` | Passes the selected policy to the differentiable current-frame forward |
| `src/engine/adversarial_workflow.py`, `run_pgd_sweep` | Passes each attack variant's policy |
| `src/engine/patch_evaluation.py`, `_evaluate_patch_frame` | Passes and records the selected policy |
| `src/engine/patch_corpus.py:116`, `prepare_patch_corpus` | Rejects policy disagreement with calibration evidence; downstream integration is incomplete in this checkout |

The conditional retains the exact same forward reference tensor values. No
parameter layout, weights, loss formula, geometric projection, or historical
state policy needs to change. There is no global model-mode switch or persistent
attribute mutation. Selecting `full` is explicit and defines a new attack
experiment; historical corpora retain their original interpretation.

PGD provenance normalization uses `PGDConfig` to supply the historical default
for omitted fields. Policy mismatch rejection is covered by the new corpus/sweep
test. Patch calibration identity includes the policy. These are appropriate
compatibility boundaries; they do not authorize bypassing old source hashes.

### Regression tests inspected and executed

The following tests passed in the independent CPU batch:

- `test_decoder_full_reference_gradient_matches_forward_derivative`: actual
  two-layer head, seed 29, nonzero regression weights, three directions and two
  finite-difference steps. Checks complete returned-tensor equality, unchanged
  weights/buffers, absent parameter gradients, corrected directional derivatives,
  and a substantial legacy derivative discrepancy.
- `test_attack_candidate_preserves_history_and_full_image_gradients`: actual
  six-camera small BEVFormer with preceding state; checks finite nonzero image
  gradients for every camera, policy-dependent derivatives, equal outputs, no
  history mutation, no parameter gradients, and restoration of the default
  derivative on a subsequent default call.
- `test_pgd_gradient_policy_is_applied_recorded_and_resume_checked`: policy
  routing, serialized provenance, mismatched-policy rejection, and sweep routing.
- Existing decoder training-gradient, history isolation, model, and trainer
  tests in the selected batch passed. The legacy omitted-policy replay path also
  passed.

The broad patch regression executes successful gradient-policy, control, and
replay assertions before failing at its new corpus integration import. Its later
corpus assertions were **not reached**, so they cannot be reported as passed.

### Additional independent six-camera derivative probe

A separate probe used seed **37**, **three** decoder layers, model width 8,
BEV 3×3 over `[-2, 2]` in each ground-plane axis, six 32×32 camera inputs,
two attention heads, FFN width 16, zero dropout, evaluation mode, frozen weights,
and normal final-regression weights with standard deviation 0.25. Synthetic
calibration put the BEV in view; a previous observation was committed once and
then held fixed. This is a synthetic detector, not the epoch-16 checkpoint.

For each output scalar, the unit direction was its full input gradient divided
by its L2 norm. Central differences used the same gradient-enabled forward mode
as autograd to avoid mode-dependent execution differences. All returned outputs
were exactly equal between policies. State-dictionary tensor version counters,
committed BEV values/token, and absent parameter gradients were checked.

| Output | Full directional derivative | Detached directional derivative | FD h=0.1 | FD h=0.03 |
| --- | ---: | ---: | ---: | ---: |
| First query normalized X center | 2.8846871e-6 | 1.1891227e-6 | 2.8125942e-6 | 2.7939677e-6 |
| First query/class logit | 1.1865610e-4 | 1.2030327e-4 | 1.1920929e-4 | 1.1920929e-4 |

The largest relative discrepancies at these two steps were **3.247%** for center
and **0.464%** for class logit. All six cameras had nonzero gradients. This
corroborates current-image routing and the corrected center dependency. The
class-logit full/legacy difference is small in this fixture, so its finite
differences alone do not strongly discriminate the two policies.

Numerical limitation recorded rather than hidden: the probe initially used
`h=0.01/0.003` and a fixed tolerance; its class-logit check at `0.003` failed.
On examination, FP32 output differences were too small for a stable small-step
oracle. Center finite differences were `1.3038516e-6` and `6.8296990e-6`; the
class-logit finite difference at `0.003` was `1.5894572e-4`. A step-size sweep
gave the stable larger-step values above, consistent with cancellation/rounding
at smaller steps. The exploratory tolerance was therefore not treated as a
production-test failure or as evidence of a remaining detach. This is finite-
precision corroboration, not an exact derivative proof or attack-strength study.

### Remaining integration failures and minimal reproductions

These are confirmed synchronization defects in the supplied working tree. The
corresponding dependencies are present on local `main`; this review did not
copy them or modify production/tests to get a pass.

**1. Missing public exports — observed test failure.**

`tests/test_adversarial.py:1887` imports `prepare_patch_corpus` and
`run_patch_corpus`, but `src/engine/__init__.py` exports neither.

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/ipaai-verification-mpl \
venv/bin/python -B -c 'from src.engine import prepare_patch_corpus, run_patch_corpus'
```

Observed: `ImportError: cannot import name 'prepare_patch_corpus' from 'src.engine'`.

**2. Worker/evaluator API mismatch — independently reproduced.**

`src/engine/patch_corpus.py:364` calls `evaluate_patch_scenes(...,
objectives=plan['objectives'])`. The actual function at
`src/engine/patch_evaluation.py:706` accepts only `config`, `run_name`, and
`eligibility_only`. Argument binding fails before any configuration or file I/O:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/ipaai-verification-mpl \
venv/bin/python -B -c 'from src.engine import evaluate_patch_scenes; evaluate_patch_scenes(None, "probe", objectives=("planar_center", "orientation"))'
```

Observed: `TypeError: evaluate_patch_scenes() got an unexpected keyword argument 'objectives'`.
Simply adding the argument without objective-aware execution, provenance, and
summary handling would not synchronize the intended implementation.

**3. Missing test annotation import — independently reproduced from the actual AST.**

`tests/test_adversarial.py:1951` declares a nested helper using
`objectives: Sequence[str]`, but the module imports no `Sequence` and does not
postpone annotation evaluation. Executing that actual function declaration in
a namespace containing its other annotation names raises
`NameError: name 'Sequence' is not defined`. The broad test has not reached it
because failure 1 occurs earlier. This is a test synchronization defect, separate
from the production API mismatch.

**Required next verification:** synchronize the missing dependency changes from
the reviewed `main` source, then rerun the failed patch regression, including
corpus scheduling, policy mismatch rejection, and resume/replay. The absent
patch CLI also needs an integration check. A new review must identify the newly
tested snapshot; the present verdict does not certify unseen synchronized files.

### AUD-001 verdict and residual uncertainty

**Partially resolved in the supplied working tree.** The mathematical correction
is verified for explicitly selected `full` experiments, and ordinary training
and legacy forwards retain their behavior. Patch corpus integration is not
verified because it is demonstrably broken by incomplete synchronization.
There is no requirement to change the default policy silently or regenerate old
attacks merely to close the numerical issue.

Frozen-checkpoint attack-strength changes, GPU memory/runtime, broad optimizer
sufficiency, and full real-corpus replay remain empirical work. No conclusion
that every full-gradient attack must outperform its detached counterpart follows
from the derivative correction.

## AUD-002 — Checkpoint lifecycle verification

### Expected state and source comparison

A resumable checkpoint must describe one coherent training state: model
parameters/buffers, optimizer moments, scheduler/scaler state, and continuation
counters. Restoring earlier parameters while keeping later optimizer state does
not describe an equivalent continuation. This follows from the update equations
and the repository's resume contract; [PyTorch's checkpoint guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html#saving-loading-a-general-checkpoint-for-inference-and-or-resuming-training)
also distinguishes inference weights from the optimizer state needed for resume.

### Corrected implementation inspected

- `EarlyStopping.on_epoch_end` (`src/utils/callbacks.py:111`) now records the
  stop decision without replacing parameters. `on_train_end` at line 119
  restores the best weights only after the training loop's checkpoint boundary.
- `Trainer._restore_inference_weights` (`src/engine/trainer.py:434`) marks the
  live model as weights-only before loading. `_check_resumable_state` rejects
  training and resumable saves after that restoration.
- Both generic `Trainer` and `BEVFormerTrainer` enforce the guard and clear it
  after a successful full checkpoint load.
- In `BEVFormerTrainer._train_impl`, validation/callbacks precede the coherent
  save, while end-of-training callbacks follow it. In the generic trainer,
  `_finalize_validation_event` already saves before validation callbacks; moving
  restoration to the end preserves a coherent saved state there as well.
- Terminal BEVFormer callback stop/wait state is serialized. Reloading it and
  calling `train()` makes no update. Deliberate continuation requires clearing
  `should_stop` and resetting `wait` after loading coherent state.

No checkpoint tensor layout, optimizer update rule, loss, or model architecture
was changed by this correction. A returned best-weight model is intentionally
an inference result, not a resumable latest state.

### Regression evidence

The following passed independently:

1. `test_base_early_stopping_restores_only_after_checkpointing`: generic trainer,
   AdamW, restoring versus non-restoring runs; saved model/optimizer/scheduler
   equality and rejection of later incoherent saves/training.
2. `test_early_stopping_saves_coherent_state_and_resumes_next_update[steps]` and
   `[epoch]`: actual BEVFormerTrainer lifecycle with a synthetic scalar detector,
   dropout, accumulation, AdamW, optimizer-step scheduling, and an enabled CPU
   GradScaler. The test compares saved parameters, optimizer moments,
   scheduler/scaler state, epoch totals, progress counters, and Python/Torch RNG.
   It distinguishes best returned weights from latest checkpoint weights,
   verifies the terminal no-op, explicitly reopens patience, and compares the
   next update against a coherent non-restoring reference.
3. Two `test_bevformer_ddp_updates_validation_and_resume[gloo-*]` cases: existing
   analytic/actual-model variants also execute the new two-rank early-stopping
   lifecycle with the scalar detector. They check cross-rank restored weights,
   coherent latest loading, terminal-stop behavior, and completion without a
   collective deadlock. The suite also retains its existing resume/update checks.

These are meaningful state/next-update tests, not merely assertions that a file
can be loaded. They address the original mixed-age failure mechanism.

### AUD-002 verdict and limits

**Fully resolved for the identified lifecycle defect in the reviewed and tested
paths.** No directly related numerical or checkpoint regression was found.
The source matches the local `main` remediation commit for all AUD-002 files.

Limits remain explicit:

- CPU GradScaler state coverage does not replace CUDA FP16 execution testing;
  CUDA/NCCL cases were not run.
- The generic trainer's older checkpoint format does not persist callback state.
  Equivalent callback-state resume for that generic format is not newly provided
  or claimed by this correction.
- Existing mixed-age checkpoints cannot be retroactively repaired by this code.
  The frozen baseline's callbacks were disabled; this review gives no reason to
  attribute this defect to that baseline or retrain it.
- On purpose, a live model restored for inference must load a coherent checkpoint
  before training or saving resumable state. Clearing that protection manually
  would fall outside the supported lifecycle.

## Test execution record

Commands ran from the repository root with temporary artifacts under `/tmp`,
bytecode writes disabled, and pytest's cache provider disabled. Existing staged
files were not edited to work around failures.

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/ipaai-verification-mpl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
venv/bin/python -B -m pytest -q -p no:cacheprovider \
  --basetemp=/tmp/ipaai-verification-tests \
  tests/test_model.py tests/test_adversarial.py tests/test_trainer.py \
  -k 'not ddp and not cli and not download'
```

Result: **166 passed, 1 failed, 8 skipped, 6 deselected**, 25.85 seconds.
The failure is the patch package export described under AUD-001. CUDA cases were
skipped; this is not a full repository or real-data test run.

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/ipaai-verification-mpl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
venv/bin/python -B -m pytest -q -p no:cacheprovider \
  --basetemp=/tmp/ipaai-verification-ddp-authorized \
  tests/test_trainer.py -k 'ddp and gloo'
```

Result with authorized local socket access: **2 passed, 63 deselected**,
26.45 seconds. The first sandboxed attempt failed both cases during process-group
initialization with `Cannot resolve 127.0.0.1 to a (local) address`; it did not
reach training. The reviewer requested escalation and reran, rather than treating
that environment failure as a code defect or reporting the agent's earlier DDP
results as independent evidence.

Total passing distinct tests in this review: **168**, with **one unresolved
repository integration failure**. The separate analytic probes are not included
in the pytest count. No expensive training, GPU attack, notebook execution, or
real-corpus generation/replay was performed.

Temporary evidence retained at report time:

```text
/tmp/ipaai-verification-snapshot.json
/tmp/ipaai-verification-tests.log
/tmp/ipaai-verification-ddp.log
/tmp/ipaai-verification-ddp-authorized.log
/tmp/ipaai-verification-probes.py
/tmp/ipaai-verification-probes.json
```

These are ephemeral, not immutable repository artifacts. Essential outputs,
conditions, reproductions, and snapshot identity are embedded in this report.
Source comparisons were refreshed from the authoritative links above; upstream
branch URLs are not pinned upstream snapshots, and no upstream model was executed.

## Preservation and follow-up

The staged patch fingerprint and SHA256s of all staged files, AGENTS.md, and the
original audit report were checked after testing. They were unchanged. The
original `AUDIT_REPORT.md` SHA256 is
`698a7daa514942b272356af70db21e1f4faccc373d893ed058d554a1b9748fb8`.

Only `docs/audits/VERIFICATION.md` was added by this review. No fixes, test edits,
instruction changes, staging, commits, or merges were performed. The original
finding IDs and historical findings remain intact; the verdicts above are a new
verification record for the specifically identified supplied tree.

## Synchronization follow-up — 2026-10-23

The user subsequently requested updating `debugging` from local `main`. The
working tree and index were synchronized to
`d6174e7ded4e60b2adb3f4c8322a3cc2ec886c15`, preserving this verification report.
No commit or merge was created: HEAD remains
`cfa294abc3bfc0ebd4c1641dea7a86e40e779b58`, with the synchronized changes staged.
All tracked contents other than this additional report match `main`. The
original AUDIT_REPORT.md remains byte-identical.

Before synchronization, the staged patch, unstaged patch, difference against
`main`, this report, and a preservation manifest were saved under
`/tmp/ipaai-before-main-sync-acllvsp7/`. These backups are temporary safeguards,
not committed artifacts. The Git index write required authorized escalation
because the sandbox mounts `.git` read-only.

Files restored from `main` during this follow-up:

```text
TASKS.md
configs/adversarial/patch.yaml
notebooks/03_adversarial_attacks.ipynb
scripts/evaluate_patch.py
src/engine/__init__.py
src/engine/patch_evaluation.py
tests/test_adversarial.py
logs/adversarial/bevformer_r50_epoch16/patch-localization-development-20261021/console.log
logs/adversarial/bevformer_r50_epoch16/patch-localization-development-20261021/coordinator.lock
logs/adversarial/bevformer_r50_epoch16/patch-localization-development-20261021/worker-cuda-1.log
logs/adversarial/bevformer_r50_epoch16/patch-localization-development-20261021/worker-cuda-2.log
logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/console.log
logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/worker-cuda-1.log
logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/worker-cuda-2.log
```

These are copies of the existing `main` content, not newly implemented fixes.
Historical logs were restored as versioned content; no experiment was resumed
and the restored lock file is not evidence of a live coordinator.

The same relevant CPU regression selection was rerun against this synchronized
source/test tree:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/ipaai-sync-mpl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
venv/bin/python -B -m pytest -q -p no:cacheprovider \
  --basetemp=/tmp/ipaai-sync-tests \
  tests/test_model.py tests/test_adversarial.py tests/test_trainer.py \
  -k 'not ddp and not cli and not download'
```

Result: **167 passed, 8 skipped, 6 deselected**, 34.95 seconds. In particular,
`test_patch_diagnostic_compares_and_replays_equal_mask_controls` now completes
its corpus scheduling, recovery, provenance, and replay assertions. The previous
missing export, missing `Sequence` import, and objective-schedule API mismatch
are eliminated by synchronizing the complete dependency changes.

The restored `scripts/evaluate_patch.py --help` also exited successfully using
the same CPU-only/temporary-cache environment. This verifies CLI imports and
argument-parser startup, not a real-data corpus execution. The prior two-rank
Gloo evidence remains applicable to the unchanged trainer files; distributed
tests were not repeated in this follow-up. Test output is retained temporarily
at `/tmp/ipaai-sync-tests.log`.

**Updated implementation verdicts:** AUD-001's explicit full-gradient correction
and its reviewed integration are now **fully resolved for the tested paths**;
AUD-002 remains **fully resolved for the identified checkpoint-lifecycle defect**.
This supersedes the earlier partial AUD-001 integration verdict only for the
synchronized source tree. Historical detached-policy experiments are unchanged.
Frozen-checkpoint attack-strength improvement, GPU memory/runtime, CUDA-specific
execution, and broader empirical robustness/replay questions remain unverified.
No other audit finding was fixed during synchronization.

## Independent verification of committed AUD-003 through AUD-005 — 2026-10-23

### Provenance and review boundaries

| Field | Verified value |
| --- | --- |
| Tested implementation | Local `main`, `d883b3f9162b527aad6574e99783622fa676b258` |
| Pre-fix control | `725520c34c2296cc9928f10f7b93bd79ab596830`, with the new commit's regression tests |
| Active checkout at review | `debugging`, `725520c34c2296cc9928f10f7b93bd79ab596830` |
| Initial dirty state | Only `docs/audits/REMEDIATION.md` modified; index clean. Its contents exactly match tested `main`. |
| Test source directory | `/tmp/ipaai-verify-aud003-005-h9uus7py` |
| Exported paths | `src`, `tests`, `scripts`, `configs`, `AGENTS.md`, `TASKS.md`, `README.md`, `requirements.txt`, `docs/audits` |
| Export archive SHA256 | `ea5b3d970676cca4f53cfd246d8310d1fae529a4f6d7f5f844879ba1ce11a222` |
| Environment | Repository virtualenv; Python 3.12; PyTorch `2.13.0+cu130`; CPU, CUDA hidden; two-rank Gloo for distributed checks |
| Uncommitted code included | None. Production code and regression tests came from the recorded commits. |
| Reviewer changes in repository | This file only; no production/test/instruction edits, staging, commits or merges |

Read applicable `AGENTS.md`, `TASKS.md`, the original findings, the modified
remediation notes, and the complete relevant production/test diff. The new
`main` commit is one commit ahead of the active `debugging` branch. Its
`REMEDIATION.md` and `TASKS.md` still describe AUD-003 through AUD-005 as
uncommitted; these are stale implementation-time statements. Git identifies
the committed implementation above. Those documents were not rewritten.

All 110 exported tracked files were compared against their Git blob IDs after
testing and remained byte-identical. The archive excludes real datasets,
checkpoints and experiment artifacts. Temporary synthetic fixtures, checkpoints,
videos and logs stayed under `/tmp`. No expensive training or real-data attack
job ran. The original audit SHA256 remains
`698a7daa514942b272356af70db21e1f4faccc373d893ed058d554a1b9748fb8`.

All file/line references in this section refer to **`d883b3f`**, not the older
production files currently checked out on `debugging`.

### AUD-003 — Configuration options and effective optimizer settings

**Original classification/severity:** Confirmed bug, Medium.
**Verdict:** Fully resolved for the identified factory filtering defect and
optimizer metadata requirement. **Confidence:** High.

**Expected behavior and source.** The project configuration/reproducibility
contract requires executed settings to reflect the requested experiment.
Unsupported constructor options must fail rather than disappear. The
[PyTorch 2.13 AdamW constructor and update specification](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/optim/adamw.py)
accept `weight_decay`, defaulting to `0.01`; `weight_decya` is unsupported.
This is an API/configuration defect, not a disagreement with a research paper.

**Implementation inspected.** `src/utils/get_config.py:20`,
`_construct_component`, now forwards all kwargs to the owning constructor and
wraps `TypeError` with configuration-path context while preserving its cause.
The loss, optimizer, wrapper, scheduler and callback factories all use it.
`build_train_config` at line 168 rejects unknown dataclass fields. Optimizer beta
conversion uses a copied mapping. Parameter-group LR rules remain supported.
`src/engine/bevformer_trainer.py:203`, `write_run_metadata`, records the effective
optimizer class/group settings in fresh and resumed environment snapshots,
excluding parameter tensors and retaining the original run snapshot.

**Independent evidence.** The tests at `tests/test_trainer.py:52`, `:78` and
`:715` pass on `main`: six invalid-option cases, supported-option behavior, and
fresh/resumed optimizer metadata. The same eight cases all fail against the
pre-fix production code: six missing exceptions, wrapper `eps=1e-6` becoming
`1e-8`, and absent optimizer metadata. These are independently rerun negative
controls, not copied remediation results.

An additional analytic probe constructed AdamW through the factory with FP64
parameter `theta=2`, explicit zero gradient, `lr=0.02`, and `weight_decay=0.2`.
With initially zero moments, its first update must be
`theta_new = (1 - lr * weight_decay) * theta = 1.992`.
The observed value was **1.992**, within `1e-12` of the oracle. The original
`weight_decya` reproduction now raises a `ValueError` naming
`optimizer.adamw.kwargs`, with the constructor `TypeError` retained as its cause.
YAML/CLI checks also passed.

**Limits.** This establishes the identified constructor-kwargs correction, not
universal validation of every possible configuration schema. Custom constructors
with permissive `**kwargs` must validate their own options. `--check-config`
does not instantiate all components; constructor validation occurs during setup,
not necessarily before model/data loading. No evidence establishes misspelled
options in the frozen baseline, and historical artifacts were not rewritten.

### AUD-004 — Faithful subset inference

**Original classification/severity:** Confirmed bug, Medium.
**Verdict:** Fully resolved for supported chronological NuScenes identities,
including nested subsets. **Confidence:** High.

**Expected behavior and source.** The serializer
`src/engine/bevformer_trainer.py:55`, `_dataset_identity`, recursively records
subset indices and the parent identity. The
[PyTorch 2.13 Subset implementation](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/utils/data/dataset.py#L350-L404)
maps each index through its immediate parent. Thus a nested subset must yield
the composed index sequence, with neither expansion to the full manifest nor
silent sorting. The project's chronological inference contract additionally
requires scene/gap resets and rejection of repeated/decreasing timestamps and
scene revisits.

**Implementation inspected.** `src/utils/data/nuscenes_dataset.py:219`,
`NuScenesDataset.from_identity`, resolves indices from the innermost parent
outward, validates bounds at each level, preserves valid negative indices, and
checks the installed base population/order and filtering policy. It infers the
base split from saved sample membership, verifies the complete token sequence,
then selects exactly the saved population. The existing sample-chain links
remain intact. `src/engine/evaluator.py:46`, `load_bevformer_inference`, uses
this reconstruction before model creation. `export_comparison_video` at line
131 selects only represented scenes. `src/engine/adversarial.py:28`,
`_checkpoint_source`, explicitly rejects subsets for the separately defined
complete-baseline frozen attack experiment.

**Independent evidence.** The four checkpoint round trips at
`tests/test_datasets.py:1141` pass for direct, simple subset, nested subset and
training-split subset identities. They check tokens/order, sample count, images,
camera/LiDAR paths and previous-sample links. Actual model calls check temporal
carry versus scene/gap resets and reset-output equality; a video export checks
the represented training scene. Invalid identities/order are covered at lines
1233 and 1264. Frozen-experiment subset rejection and the existing shared-loader
and two video-layout CLI regressions also pass.

Against the pre-fix code, the direct checkpoint case passes while all three
subset cases reproduce **`KeyError: 'manifest'`** in the loader. An additional
independent list-composition oracle tested **20 three-level nested selections**
using seed 53, shuffled intermediate indices and positive/negative outer indices.
Every reconstructed token list exactly matched the independently composed list;
the original dataset population remained unchanged. These probes used synthetic
on-disk nuScenes fixtures and the real dataset loader.

**Intentional restrictions and limits.** Empty, duplicate, nonchronological and
scene-revisiting selections are rejected explicitly. They are not silently
reordered. Legacy direct manifest-only identities retain validation-split
behavior; indexed subsets require saved base tokens. The base split must be
installed because reconstruction validates it before selecting samples. This
does not add support for arbitrary dataset subclasses or partially installed
base splits. Manifest/metadata retain the base context; `sample_tokens` and
`len(dataset)` define the inference population. No real frozen checkpoint was
loaded in this review.

### AUD-005 — Exact generic distributed evaluation population

**Original classification/severity:** Confirmed bug, Medium.
**Verdict:** Fully resolved for the identified padding bias in generic
validation/test evaluation. **Confidence:** High for the reviewed CPU/Gloo path.

**Expected behavior and source.** For per-sample losses `l_i`, evaluation must
compute `sum(l_i) / N` over the intended population exactly once. The
[PyTorch 2.13 DistributedSampler implementation](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/utils/data/distributed.py)
pads indices when `drop_last=False`; dropping the tail would instead omit real
observations. The correction may use rank-zero evaluation, as the original
finding explicitly recommended.

**Implementation inspected.** `src/engine/trainer.py:365`, `_build_sampler`,
assigns the full sequential evaluation population to rank zero and empty
samplers to other ranks. Distributed training sampling remains unchanged.
`_evaluation_model` at line 617 broadcasts parameters/buffers before evaluation;
`_run_validation_loop` at line 628 and `evaluate` at line 988 call the unwrapped
model, avoiding DDP forward collectives on ranks without batches. Scalar
reductions share global metrics. Prediction gathering excludes empty arrays;
rank zero receives the complete ordered population and other ranks return empty
arrays. BEVFormer-specific sampler/evaluation overrides remain in place.

**Independent analytic oracle.** For `x=[0,1,2]`, `y=[10,1,2]` and
`prediction=2*x+2`, errors are `[-8,3,4]`. Therefore MSE is
`(64+9+16)/3 = 29.6666666667` and MAE is `(8+3+4)/3 = 5`.
Padding index zero once gives MSE `153/4 = 38.25` and MAE `23/4 = 5.75`.

The actual two-rank Gloo regression at `tests/test_trainer.py:1632` reports
**29.6666666667 / 5.0** for both validation and test on `main`, with exactly
three ordered predictions. The same regression against pre-fix production code
fails with **38.25 / 5.75** and four predictions ordered `[0,2,1,0]`.
The one-sample old-code case duplicates its prediction even though its scalar
average happens to be correct; the correction returns it once. The empty
population returns zero metrics and empty arrays. Rank-specific arrays, metric
inputs, synchronized divergent buffers, restored validation mode and a subsequent
DDP backward/update all satisfy the regression assertions.

An additional sampler-only oracle covered **39 population/world-size pairs**:
sizes 0 through 12 with 2, 3 and 4 ranks. The concatenated evaluation indices
were exactly `range(N)` in every case. This extends population-boundary coverage;
it is not a claim of three-/four-rank process-group execution.

**Tradeoffs and limits.** Evaluation throughput is now single-rank. Every rank
must participate in synchronization/reductions. The generic metric still uses
its existing sample-weighted batch-call semantics; arbitrary nonadditive metrics
are not newly converted into pooled metrics. CUDA/NCCL, multi-node execution and
models with their own forward-time collectives were not exercised. Previously
biased generic reports require reevaluation; the evidence does not establish
that frozen BEVFormer reports used this affected path.

### Executed tests, negative controls and regression scope

All commands ran from the archived test directory with this environment:

```bash
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/tmp/ipaai-verification-345-mpl
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
```

Interpreter: `/home/thanh/IPAAI/venv/bin/python -B -m pytest`.
Common arguments: `-q -p no:cacheprovider --tb=short --show-capture=no`.
Each invocation used a distinct `/tmp/ipaai-verification-345-*` `--basetemp`.

| Selection on `d883b3f` | Independently observed result |
| --- | --- |
| `tests/test_trainer.py tests/test_datasets.py tests/test_adversarial.py tests/test_model.py -k 'not ddp and not cli and not download'` | **255 passed, 8 skipped, 16 deselected**, 40.04 s |
| `tests/test_trainer.py::test_training_yaml_validation_and_cli tests/test_datasets.py::test_video_evaluation_cli_uses_checkpoint_and_exports_synchronized_frames` | **3 passed**, 35.52 s |
| `tests/test_trainer.py -k 'generic_ddp or (ddp and gloo)'` | **3 passed, 71 deselected**, 39.49 s, outside sandbox with authorized local networking |

Total: **261 distinct tests passed**, eight CUDA tests skipped. Ten cases from
the broad selection remained deselected after the separate CLI/Gloo runs.
The Gloo selection includes both existing BEVFormer synthetic/actual-model
update, validation, checkpoint and resume checks. Model/adversarial tests also
recheck the earlier decoder-gradient-policy and patch-corpus integration paths.
No directly related regression was detected in these selections; this is not a
claim that the entire repository test suite or real-data experiments ran.

The first Gloo attempt inside the sandbox failed all three selected tests at
process-group initialization with `Cannot resolve 127.0.0.1 to a (local) address`.
This was an environment failure before evaluation. The authorized rerun above
passed; no GPU was enabled.

To check that the regressions distinguish the defects, a second temporary tree
used `src`, `scripts` and `configs` from `725520c` with `tests` from `d883b3f`:

| Negative-control selection | Observed result on old production code |
| --- | --- |
| `tests/test_trainer.py tests/test_datasets.py -k 'config_factories or optimizer_metadata_records or inference_checkpoint_preserves_subset_population'` | **11 failed, 1 passed, 149 deselected**, 4.33 s; eight AUD-003 failures, three AUD-004 subset failures, direct-loader control passes |
| `tests/test_trainer.py::test_generic_ddp_evaluation_matches_single_process` | **1 failed**, 12.15 s; actual padding bias and duplicate populations reproduced outside the sandbox |

Those expected failures belong to the old-code controls, not the corrected
commit. They are not counted as passing verification tests.

Temporary evidence locations:

```text
/tmp/ipaai-verify-aud003-005-h9uus7py/verification_snapshot.json
/tmp/ipaai-verification-345-cpu.log
/tmp/ipaai-verification-345-cli.log
/tmp/ipaai-verification-345-ddp.log
/tmp/ipaai-verification-345-ddp-authorized.log
/tmp/ipaai-verification-345-old.log
/tmp/ipaai-verification-345-ddp-old.log
/tmp/ipaai-verification-345-independent.json
```

These are temporary aids, not durable repository artifacts; the decisive
inputs, commands and observations are recorded above. All three reviewed
Medium-severity bugs can be closed for the stated implementation scope on
`d883b3f`. No further production correction is indicated by this review.
AUD-006 and the original unverified scientific/empirical questions remain open.
CUDA/NCCL behavior, real-checkpoint clean evaluation, full-versus-detached attack
strength, GPU resource use and independent real-corpus inference replay remain
outside this verification. Successful infrastructure tests do not justify
retraining the frozen detector or relabeling historical robustness results.

## Independent study verification — 2026-10-24

### Reviewed state and procedure

| Field | Value |
| --- | --- |
| Reviewed `main` commit | `7d217fb8f1393dc2dff48a403a589e509c1bb07b` |
| Parent implementation | `d883b3f9162b527aad6574e99783622fa676b258` |
| Active `debugging` HEAD | `adde8be9c2011508eeef8de35b13a2bf9a52b88d` |
| Initial working-tree difference | Only `docs/audits/REMEDIATION.md`, whose bytes match reviewed `main`; no staged changes |
| Isolated source/test directory | `/tmp/ipaai-verify-7d217fb-5jbdjvxu` |
| Source archive SHA256 | `96396b4c6debeb6cd29eb254510d55966953d23a14266f6f6069f54a46bf7cfe` |
| Execution environment | Python 3.12, existing virtualenv, CPU with CUDA hidden; temporary files under `/tmp` |
| Uncommitted production code tested | None |

Read applicable instructions, the parent/new commit diff, remediation notes,
original AUD-001/AUD-012/AUD-013 findings and the new
`scripts/prepare_attack_study.py`. Tested archived code, preserving the active
checkout. All 112 archived tracked files remained equal to their Git blobs after
verification. The main commit has no changes under `src/` or `tests/`; the new
Python surface is the study CLI, not a new detector or attack algorithm.

Saved experimental artifacts are local files, mostly outside Git. Their checks
below are tied to recorded hashes as well as the reviewed code commit. A
temporary, independently written verifier used public dataset/metric APIs and
direct JSON/NPZ inspection. It did not import the study script or rerun its
mutating finalizer. It recomputed pooled metrics from saved predictions; it did
**not** recompute those predictions with the detector. No GPU job, training,
attack generation or corpus replacement was launched.

### AUD-001 — Correction and new empirical evidence

**Classification:** Previously confirmed derivative limitation, High; the
reference training detach is intentional. **Verdict:** The explicit full-gradient
implementation remains resolved for the previously established scope.
**Confidence:** High for source/CPU regression results and saved-artifact
consistency; the reported GPU forwards were not independently rerun here.

The [official BEVFormer decoder](https://raw.githubusercontent.com/fundamentalvision/BEVFormer/master/projects/mmdet3d_plugin/bevformer/modules/decoder.py)
still detaches refined references. The local opt-in policy at
`src/models/detection_head.py:145` retains their current-input derivative without
altering forward values, training defaults or fixed previous-frame memory.
The [attack paper, Section 4.1](https://arxiv.org/html/2301.10766v2#S4.SS1)
uses gradient-based pixel optimization; correct input differentiation and
finite-budget optimizer success are separate requirements. A more faithful
derivative can follow a different trajectory and need not win every comparison.

`tests/test_model.py:596` checks decoder finite differences and forward equality;
`tests/test_adversarial.py:691` checks policy routing/provenance, and the existing
sweep/patch integration tests check controls and replay. These passed again.
The README/AGENTS additions correctly distinguish explicit `full` experiments
from legacy `detached` settings. The new YAML selects full gradients, 80 updates,
one random start, front camera, epsilon `5/255` and step `0.5/255`, matching the
legacy corpus optimization settings apart from the intended policy change.

Fresh read-only artifact checks established:

- All **72 production-source hashes** in the preparation manifest match the
  reviewed `main` tree. The checkpoint bytes match
  `62771c91952ad4524107ab3e71d370b439202484152ac6dc5d11236a574fe4fb`.
- Calibration and confirmation scene sets are disjoint within this study and
  contained in the 30 development scenes. Prior attack use of both pools is
  disclosed; these are not previously untouched samples.
- The saved clean gate reports four exact historical prediction matches,
  detached/full forward equality, unchanged model state, and a 6,019-sample
  validation population. Its population count agrees with the saved source
  contract. This is reported four-sample forward evidence, not an independently
  repeated full validation run.
- All **16 short benchmark jobs**, **100 benchmark attack/control artifacts**,
  and their saved aggregates pass hash/recomputation checks. Recorded peak
  allocated/reserved memory is **6.765/7.160 GiB** on the benchmark hardware;
  this review did not remeasure GPU memory or assert laptop throughput.
- All **eight initial comparison jobs** are complete on their first attempts.
  Their exact sample schedules, checkpoint/configuration identities, frame and
  perturbation hashes, saved replay flags and pooled metrics verify. There are
  eight PGD pairs and 32 optimized patch-arm pairs. Pairing preserves targets,
  support, history, seeds, initial objectives and identical controls.

The initial **20-step** PGD calibration mAP recomputes to clean **0.205285**,
detached **0.090577**, full **0.080809**. This is not the corpus-setting comparison:
the frozen primary corpus used **80 steps**. Patch outcomes are mixed: on four
paired-policy observations, orientation joint-arm mAP is **0.311686 detached**
versus **0.388696 full**; on four all-camera-policy observations it is
**0.188980 detached** versus **0.143118 full**. These populations differ and
must not be pooled into a camera-policy ranking.

### Focused 80-step PGD pairing — independently completed in this review

The remediation notes leave paired review pending. The available artifacts now
permit the following bounded conclusion. All twelve full-gradient records match
their legacy `half_80` counterparts on sample identity, chronological warmup,
observation/source-image fingerprints, targets, seed, budget and selected camera.
Clean and random-noise predictions and the first two objective-trace entries
(clean and random initialization) are exactly equal. The saved history-source
entries also agree. Both policies use the same checkpoint and optimization
settings apart from decoder gradient policy.

The **24 selected perturbation archives** pass hash checks. Stored delta arrays
are finite, have the expected front-camera shape and satisfy the recorded Linf
budget within `1e-7`. All twelve random-noise arrays are exactly equal between
policies. Legacy archives use `fp32_v1`; new archives use
`fp32_sparse_roundoff_v2`. New random-noise corrections are empty, while some
PGD archives have sparse roundoff corrections. The encoding difference was
handled explicitly; raw NPZ byte equality is not expected for attacked images.
No fresh RGB reconstruction/detector inference was performed in this review.

Metrics below were independently aggregated using the repository's existing
prepared-ego-box evaluator on each exact saved population. They are **not
official full-validation NDS results**, nor confidence intervals or evidence of
population-wide superiority. Lower attacked mAP means greater detection degradation.

| Population | Frames | Clean mAP | Noise mAP | Detached 80-step mAP | Full 80-step mAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | 8 | 0.205285 | 0.221052 | **0.060268** | 0.074225 |
| Confirmation | 4 | 0.226984 | 0.205726 | 0.119217 | **0.018246** |

Full gradients produce a larger best classification objective on **4/8**
calibration frames and **1/4** confirmation frames. Mean best objectives are
62.8913 detached versus 66.7871 full on calibration, and 9.42415 versus 9.19590
on confirmation. Thus even the large confirmation mAP decrease does not imply
a higher surrogate objective on every frame. It is scientifically incorrect
to summarize these results as a uniform improvement under the corrected gradient.

### AUD-012 — Attack sufficiency remains open

**Original classification:** Unverified assumption/coverage gap; severity not
assigned. **Verdict:** Partially addressed, not resolved. **Confidence:** High
that the available study does not establish the proposed sufficiency criteria;
global attack optimality remains unknown.

The new study plan predeclares samples, resource limits and sensitivity
tolerances. `scripts/prepare_attack_study.py:62`, `_prepare`, records the
20/40/80 PGD and 80/160/320 patch recipes, step-size/restart alternatives and
confirmation rules. `_prepare_comparison` at line 597 schedules only the initial
calibration-policy stage. `_finish_comparison` at line 854 reports paired
outcomes and final-quarter gains; it does not implement or establish completion
of the deferred broader sensitivity/selection study. The focused 80-step YAML
adds useful PGD evidence, not a replacement proof of convergence.

For an independent late-trajectory check, define

```text
B_k = max objective among recorded candidates through iteration k
relative late gain = (B_80 - B_60) / max(abs(B_60), 0.001)
```

The saved full-gradient traces yield:

| Population | Median relative gain, steps 60–80 | Maximum relative gain |
| --- | ---: | ---: |
| Calibration | **4.6832%** | **135.6452%** |
| Confirmation | **12.9986%** | **14.5336%** |

These exceed the plan's numerical 1% median / 5% per-case improvement tolerances.
This within-run diagnostic is not the deferred cross-recipe acceptance test;
it nevertheless gives no basis to claim a plateau at 80 updates. The analytic
best-so-far invariant `B_(k+1) >= B_k` also explains why nondecreasing gains alone
cannot certify convergence. Neither mathematically correct gradients nor
successful replay supplies the missing schedule/restart evidence.

**Recommended next verification:** Review this paired evidence, then use a
bounded, explicitly chosen sensitivity check for the unresolved PGD cases and
the reserved patch samples. Report surrogate gains, detection degradation,
disappearances and survivor errors separately. Keep the large deferred matrix
optional; reducing its scope must not silently mark its acceptance criteria
as passed. No full-corpus regeneration or retraining is approved by this review.

### Historical runner availability and regression-test limits

The initial comparison plan pins runner SHA256
`107381be6c2b2fed80158834db32fd4578e579015c6b240fba3f810be938d512`.
Its archived runner was removed during the documented cleanup. The committed
`scripts/prepare_attack_study.py` hashes to
`d0f1d34eaedf726f96ca05e3c5d65f9fa293d9ac53051da76362374de2cad70d`.
The old clean-gate runner and preparation verifier are also unavailable at
their recorded paths. This is a **confirmed reproducibility limitation**, not
evidence that surviving predictions or metrics are corrupt. The notes disclose it.

Minimal reproduction with reviewed `main` code, its versioned `plan.sha256`,
and the existing local reports available:

```bash
PYTHONPATH=. python scripts/prepare_attack_study.py verify-comparison \
  --comparison-plan logs/adversarial/bevformer_r50_epoch16/audit-gradient-comparison-20261024/plan.json
```

At `scripts/prepare_attack_study.py:702`, this raises:

```text
ValueError: Runner changed after planning; restore the matching script revision before executing this plan.
```

This was reproduced in the isolated tree before any finalizer/lock writes.
An initial invocation from the older `debugging` directory instead failed
because that branch lacks the new versioned `plan.sha256`; supplying the exact
sidecar from `7d217fb` under `/tmp` exposed the runner mismatch above. Neither
failure was bypassed, and no historical plan/hash was changed.

The independent read-only checks described here recover report-level
verification from surviving evidence. They do not restore the deleted runner or
make an exact historical execution reproducible. Any future maintenance should
retain executable revisions in Git and separate read-only artifact verification
from execution/resume identity checks. Do not rewrite historical hashes to fit
the current runner. A regression should establish that verification can inspect
an old completed run without allowing execution under changed source.

No new automated tests accompany the 1,078-line study CLI. The two cited reused
execution regressions do not directly test its coordinator, interruption/cap
accounting, finalizer, or changed-runner behavior. This review inspected those
paths, checked real saved outputs and exercised CLI startup/rejection; it did
not simulate all coordinator failure/resume paths. This remains a coverage gap,
not a newly established numerical defect in the detector or optimizer.

### AUD-013 and remaining boundaries

**Verdict:** Independent patch-corpus inference replay remains unverified.
`comparison.json` explicitly records `independent_patch_replay: false`; the
preparation verification makes the same distinction. This review checked hashes,
saved support/replay flags and recomputed aggregates. It did not reload the
detector in a fresh process and infer saved patches over a completed corpus.
The new commit adds no such replay implementation. Do not close AUD-013 from
these results or treat this limitation as a demonstrated replay failure.

### Tests and durable evidence

From the archived `main` tree, with `PYTHONPATH=.`, CUDA hidden,
`PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and
`MPLCONFIGDIR=/tmp/ipaai-verify-7d217fb-mpl`:

```bash
/home/thanh/IPAAI/venv/bin/python -B -m pytest -q -p no:cacheprovider \
  --basetemp=/tmp/ipaai-verify-7d217fb-tests \
  tests/test_model.py tests/test_adversarial.py \
  -k 'not cli and not download' --tb=short --show-capture=no
```

Result: **114 passed, 3 skipped, 1 deselected**, 25.05 seconds. CUDA-only tests
were skipped. CLI `--help` passed. Existing AUD-002–AUD-005 code is unchanged;
their previous CPU/Gloo evidence remains applicable and was not relabeled as
new execution. The artifact verifier checked **516 distinct file hashes**,
including production source and checkpoint bytes, and exactly recomputed the
saved benchmark/comparison/complete focused-run metrics. The 80-step
calibration/confirmation split metrics above are new auditor aggregations.

Evidence roots, relative to the repository:

```text
outputs/adversarial/bevformer_r50_epoch16/audit-strength-preparation-20261023/
logs/adversarial/bevformer_r50_epoch16/audit-gradient-comparison-20261024/
outputs/adversarial/bevformer_r50_epoch16/audit-gradient-comparison-20261024/
logs/adversarial/bevformer_r50_epoch16/pgd-full-gradient-check-20261024-plan.json
data/adversarial/bevformer_r50_epoch16/pgd-full-gradient-check-20261024/
data/adversarial/bevformer_r50_epoch16/pgd-primary-phase10-20261011-development/half_80/
```

| Evidence file | SHA256 |
| --- | --- |
| Preparation `plan.json` | `54b6ff427f13a3259c37caf0bafbea677bea414163817cbfc23064b37b39bbe0` |
| Preparation `clean_gate.json` | `5c79e18f071c5aebe151347ed32eae356ebb06e5198ea26b73a7defc321253f9` |
| Initial comparison `plan.json` | `80f3880f937be1c1256596a91041274f610fb54d0610f850e616f2638fed782f` |
| Initial `comparison.json` | `03b0104cca0f304527eca2387c532bd174d9c59def388573785265a3a6505c88` |
| Legacy `half_80/records.json` | `7b13e2f9b1bb5a625369d7e15171174cdee06239372a25e7a8a7d60d10f6c188` |
| New `full_80/records.json` | `182cb691232b42027b3797ef9b277e6c736490c77c700d63753eb5e0636be7d0` |

Temporary auditor evidence: `/tmp/ipaai-verify-7d217fb-artifacts.json`,
`/tmp/ipaai-verify-7d217fb-npz.json`,
`/tmp/ipaai-verify-7d217fb-tests.log`, and
`/tmp/ipaai-verify-7d217fb-cli-isolated.log`. These temporary files are not
durable project artifacts; decisive values, commands and hashes are recorded
above. Prior verification sections and original audit findings remain intact.
AUD-006 and the other previously documented scientific uncertainties are
unchanged. Only `docs/audits/VERIFICATION.md` was edited; nothing was staged,
committed, merged, regenerated or deleted by the reviewer.

## Review — RGB range correction and active PGD corpus, 2026-10-30

### Identity and scope

| Field | Reviewed state |
| --- | --- |
| Latest local `main` tested | `4124fd8cea70059eb56f38d1dd10f3a254158613` — Fix RGB resize roundoff and document retired audit work |
| Parent also inspected | `b83d0be5e05ac48b55943b472b21dbb1282163da` — parallel PGD generation and patch retirement |
| Active checkout | `debugging`, `9c9da0afd882648dac9b4434855648e489aea8ec` |
| Synchronization | Checkout is **not synchronized** with latest `main`; verification used an isolated archive of `main`, not the older checkout implementation |
| Uncommitted implementation included | None; checkout clean at review start; tested archive contains committed files only |
| Environment | Python 3.12, PyTorch `2.13.0+cu130`, CPU, CUDA hidden |
| Temporary snapshot | `/tmp/ipaai-verify-4124fd8-w_erxqtw` |
| Exported archive SHA256 | `90627d0f21cf184818212ff4f88c8eb809aa9cf11039ee569563a8cc271f93cb` |

Read applicable `AGENTS.md`, linked `TASKS.md`, the latest active remediation
register, original findings and earlier verification. Only this verification
file is edited under the user's narrower audit scope. No source/test/instruction
changes, staging, commit, merge, branch synchronization or artifact regeneration.
All line references below identify the tested `main` revision.

### RGB-range follow-up — fully resolved for the reproduced defect

**Confidence: high.** This is the separately named follow-up in `REMEDIATION.md`,
not closure or renumbering of AUD-006. It caused valid saturated uint8 images to
fail strict normalization at some small output resolutions.

**Expected mathematics.** A bilinear antialias output is a normalized weighted
average, `y = sum(w_i*x_i)`, with nonnegative weights summing to one. Therefore
`0 <= x_i <= 1` implies `0 <= y <= 1` in exact arithmetic. For constant white,
`y = 1`. Finite-precision accumulation can violate that invariant slightly;
[PyTorch's numerical-accuracy documentation](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html)
explains finite precision and backend-dependent results. That documentation is
context, not evidence that a particular kernel/version produces the measured
overshoot: the CPU experiments below establish that on the installed version.

**Implementation/source trace.**
`src/utils/data/transforms.py:147`, `ImagePreprocessor.resize_rgb`, performs
FP32 antialiased bilinear interpolation and now projects its output onto `[0,1]`
at line 157. Input must be uint8 (line 133). Perturbations are added afterward.
`normalize` (line 162) still rejects nonfinite or even slightly out-of-range
external RGB (line 184), and computes `(rgb-mean)/std` (line 191) without
clamping or detaching. Thus the correction cannot silently accept an invalid
attack input or suppress its normalization derivative. Intrinsic scaling remains
unchanged at `resize_intrinsics`; the AUD-006 convention offset remains.

**Independent numerical oracle and negative control.** Native 900×1600 RGB
with constant channels `[0,128,255]`, converted through both parent and corrected
preprocessors on CPU:

| Output H×W | Parent maximum | Entries above 1 | Maximum correction | Parent normalization |
| --- | --- | --- | --- | --- |
| 450×800 | 1.0 | 0 | 0 | succeeds |
| 64×112 | 1.000000238418579 | 1,121 | 2.384185791015625e-7 | rejects valid input |
| 32×64 | 1.0000003576278687 | 28 | 3.5762786865234375e-7 | rejects valid input |
| 45×80 | 1.0 | 0 | 0 | succeeds |

Every corrected output is finite and bounded. Every previously in-range entry
and all intrinsic entries (including nonzero skew) are bitwise unchanged.
An independent differentiation check gives `d sum(normalize(rgb))/d rgb = 1/std`
exactly at all four sizes. Existing tests also exercise noncontiguous inputs
under CPU BF16 autocast. This is evidence for the tested preprocessing/gradient
contract, not universal bitwise equivalence across devices.

The newly added bounds test is
`tests/test_datasets.py:82`, `test_uint8_resize_preserves_rgb_bounds_and_in_range_values`.
Strict rejection of NaN, 1.01, `1+float32.eps`, and `-1e-8` is tested at
`tests/test_adversarial.py:78`. Running these **new tests against parent production
code** produces **2 failed, 5 passed, 133 deselected**: both small-resolution
bounds cases fail, while 450×800 and all strict-rejection cases pass. This
negative control demonstrates that the regression distinguishes the correction.

Minimal reproduction on the parent (CPU PyTorch 2.13.0):

```python
import torch
from src.utils.data.transforms import ImagePreprocessor
images = torch.tensor([0, 128, 255], dtype=torch.uint8)
images = images.view(1, 3, 1, 1).expand(1, 3, 900, 1600)
transform = ImagePreprocessor((32, 64))
rgb, _ = transform.resize_rgb(images, torch.eye(3)[None])
print(rgb.max().item())  # parent: 1.0000003576278687; corrected: 1.0
transform.normalize(rgb)  # parent raises ValueError; corrected succeeds
```

No remaining defect in this correction was established. The small numerical
projection is appropriate at this uint8-to-RGB boundary. It is not evidence
that modifying calibration geometry, training weights or attack objectives is
necessary. The remediation agent reports two real-frame GPU replays; those are
reported evidence, **not GPU tests independently rerun in this review**.

### Classification PGD workflow and retired branches

The intervening commit adds whole-scene parallel generation and checksum-bound
replay/merge. `src/engine/adversarial_workflow.py:92`, `merge_pgd_shards`, verifies
shard completion, replay certificates tied to record hashes, frozen
checkpoint/contract/configuration, exact scene/sample schedules, nonoverlap,
perturbation path containment and hashes, then recomputes metrics over the full
ordered population. It preserves shard files because canonical records reference
them. `run_parallel_pgd_corpus` records the immutable schedule/source plan and
starts GPU workers. `adversarial_corpus.verify_adversarial_corpus` reloads a
model, initializes new temporal states and re-infers observations before comparing
predictions and pooled metrics. This is a separate inference pass in each worker;
it need not be a separate operating-system process.

`tests/test_adversarial.py:1066`,
`test_scene_shards_preserve_corpus_metrics_and_independent_replay`, passes:
single-run versus two-shard metrics, canonical replay, preserved archives,
changed schedule rejection, modified certificate digest rejection, missing-worker
rejection and duplicated-worker rejection. The selection test at line 1134
rejects empty, repeated and unknown scenes. Classification PGD's no-mask numerical
path survives removal of patch/localization paths; configuration rejects the
retired objective while preserving inert legacy metadata and empty `localization`
reports. Related CPU attack/model/metric regressions pass.

This verifies the exercised CPU scene selection, generation, replay and merge
paths. It does **not** fully exercise real multiprocess CUDA launch, interruption,
worker death, lock contention, or changed-source resume. Those remain targeted
coverage gaps, not demonstrated implementation failures. No GPU generation was
launched during this review.

### Executed regression commands

Commands ran from the archived tree using
`/home/thanh/IPAAI/venv/bin/python -B`, `PYTHONPATH=.`,
`CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`,
`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and
`MPLCONFIGDIR=/tmp/ipaai-verify-4124-mpl`. Pytest caching was disabled; temporary
outputs were directed under `/tmp`.

```bash
python -B -m pytest -q -p no:cacheprovider \
  --basetemp=/tmp/ipaai-verify-4124-tests \
  tests/test_datasets.py tests/test_geometry.py tests/test_adversarial.py \
  tests/test_model.py tests/test_metrics.py \
  -k 'not cli and not download' --tb=short --show-capture=no
```

**213 passed, 3 skipped, 10 deselected in 21.48 seconds.** The skipped cases
require CUDA; CLI/download exclusions are explicit and are not claimed tested.

With `NUSCENES_DATAROOT=/home/thanh/IPAAI/data`:

```bash
python -B -m pytest -q -p no:cacheprovider \
  --basetemp=/tmp/ipaai-verify-4124-real tests/test_integration.py \
  -k 'real_rgb_resize_and_intrinsics or real_loader_from_saved_config or real_prepared_batch_and_devkit_boxes or (real_bevformer_trainer_accumulation_and_resume and cpu)' \
  --tb=short --show-capture=no
```

**5 passed, 13 deselected in 74.37 seconds.** These cover first/history real-image
resize and calibration, saved-configuration loading, prepared boxes against the
devkit, and a small CPU accumulation/resume test. This is inexpensive integration
verification, not a full training experiment. Combined corrected-tree execution:
**218 passed, 3 skipped**. The two intentionally failing parent cases above are
separate negative controls.

Temporary detailed evidence:
`/tmp/ipaai-verify-4124-tests.log`, `/tmp/ipaai-verify-4124-real.log`,
`/tmp/ipaai-verify-4124-parent.log`, `/tmp/ipaai-verify-4124-resize.json`.
These files are temporary; decisive observations and reproducible commands are
recorded here. The implementation agent's earlier 158/7 test counts precede its
rollback and are not relabeled as results of this review.

### AUD-012 — completed corpus evidence and remaining uncertainty

Read-only artifact verification examined
`pgd-full-gradient-evaluation-20261024` under the matching
`data/adversarial/bevformer_r50_epoch16/`,
`outputs/adversarial/bevformer_r50_epoch16/`, and
`logs/adversarial/bevformer_r50_epoch16/` roots. This inspection did not invoke
mutating corpus merge/replay commands on the saved artifacts.

The independent checker established:

- Exactly **120 scenes / 4,814 unique samples**, partitioned into two disjoint
  workers of **60 scenes / 2,407 samples** each, with canonical order equal to
  the frozen plan and shard rows equal to canonical rows except for the intended
  perturbation path prefix.
- All **4,814 perturbation archives** exist inside their expected shard and match
  their recorded SHA256. All recorded perturbation magnitudes satisfy the saved
  epsilon plus declared roundoff allowance. This checks recorded bounds and
  intact payload bytes; it does not independently reconstruct every perturbed
  observation or establish every numeric bound from its pixels.
- Both worker replay certificates report a complete fresh inference pass and
  exact metric equality, with the correct sample count and a digest matching
  their current records. The canonical records, manifest and replay certificate
  agree on SHA256
  `5fd95ddcb0a58e90d0069f4556dc446265a2e3f67e30521ec7bebca1c027e5a3`.
- The frozen checkpoint bytes independently hash to
  `62771c91952ad4524107ab3e71d370b439202484152ac6dc5d11236a574fe4fb`,
  matching the plan and source metadata. Shards agree on the frozen checkpoint
  and contract identity.

**Important provenance qualification.** `execution.json` records generation at
`7d217fb8f1393dc2dff48a403a589e509c1bb07b` **with uncommitted implementation**.
It does not identify execution of the newly tested `4124fd8` tree. Of the
83 source-file hashes in the original plan, 63 match current `main`, 10 have
changed and 10 files have been removed. Changes include the PGD workflow,
classification-only cleanup and resize clamp; removed files belong to retired
patch/study code. Historical source hashes were not rewritten. A Git SHA alone
is insufficient to reconstruct that dirty generation environment; per-file
hashes identify it but do not themselves preserve missing source bytes.

The completed worker replay certificates are evidence of the recorded run's
separate chronological inference checks. This auditor independently validated
their binding to unchanged records/payloads, **not** a new full-corpus GPU
inference pass with current `main`. The new preprocessing CPU tests and prior
reported two-frame GPU check cannot establish universal current-revision GPU
replay. Source-sensitive resume must continue to reject changed implementations;
artifact inspection must not bypass that guard or silently rewrite provenance.

**Verdict for AUD-012:** corpus generation/replay and selection for sanitization
are documented and supported by surviving artifacts. Optimization sufficiency
and convergence remain unverified. One 80-update, one-restart classification
attack at a fixed step size is not a convergence study. Accepting this corpus
for the next project stage does not authorize worst-case or adaptive robustness
claims and does not reopen the cancelled patch study.

**Other active dispositions.** AUD-006 remains a documented pixel-center
convention limitation with correction declined. AUD-011 requires a same-population
official evaluator comparison before official benchmark claims. AUD-013 is
retired because its affected patch implementation and payloads were removed;
its historical replay gap and projected-mask limitation were not repaired or
validated by deletion. Preserve earlier records as historical evidence, and do
not treat their deleted artifact references as currently replayable.

The metric check uses the public `NuScenesDetectionMetrics` accumulator from
the archived `main`, independently of the corpus `_summarize` function. For
each canonical JSONL record, it converts box/score arrays to FP32 and labels to
int64, reshapes empty boxes to `[0,7]`, and updates each arm with its sample token
and the same saved targets. Each accumulator pools the complete population
before `compute()`. Compare the JSON-normalized result to `metrics.json['arms']`:

```python
computed = {arm: metric.compute() for arm, metric in accumulators.items()}
assert json.loads(json.dumps(computed)) == saved_metrics['arms']
```

JSON normalization is necessary because `AP_by_distance` uses numeric keys in
memory and string keys on disk. The initial auditor script incorrectly compared
those representations directly and stopped at that assertion. The temporary
script was corrected to compare the same serialized representation and persist
each arm's recomputed values. This harness error is not a production defect;
no comparison tolerance or numerical criterion was relaxed.

**Final artifact/metric result: PASS.** All three JSON-normalized arm reports
match exactly, including per-class AP, distance-threshold AP, TP errors,
availability fields and sample counts, not just rounded mAP:

| Arm | Independently recomputed diagnostic mAP |
| --- | --- |
| Clean | 0.2833823832515615 |
| Random noise | 0.2810079582259829 |
| Full-gradient PGD | 0.08391919931891817 |

Hashed perturbation payloads total **28,590,958,378 bytes**. Saved best-iterate
selection is at iteration 80 for **995 / 4,814 frames**. This observation neither
proves nor resolves convergence; the required budget/restart sensitivity evidence
is still absent. The historical detached-corpus comparison in the remediation
register is not a new paired rerun in this review.

| Evidence | SHA256 |
| --- | --- |
| worker-0 records.jsonl | `ee07885037aa9cc76f750a59fe4fc639f1595e79142712fee221faeb709d37f1` |
| worker-1 records.jsonl | `c4c5c1b339bd108ccae90161b6c00cb1741dabfc91edd8a67f436fec8a393c64` |
| logs/plan.json | `4ddff9cab2bc503f2ad1e7181dff78ed879851f4d34e2622ae190c5b4ade4f5d` |
| logs/execution.json | `95580d7939ee83ed9570a3265fe3bc2d4c7ab63c13a4def9ce6649b399cce0c0` |
| outputs/metrics.json | `5f5786ae8b5e0e4ddb51fe0be35628c6015e1a1adbac27fcf92433df27fd95da` |
| outputs/replay_verification.json | `2f73df2287a02dff936bad3647dcb07831f22e1fd83ced191ccfc7f7fefabd01` |

Read-only checker and detailed output remain temporarily at
`/tmp/ipaai-verify-4124-artifacts.py`,
`/tmp/ipaai-verify-4124-artifacts.json`, and
`/tmp/ipaai-verify-4124-artifacts-rerun.log`; per-arm recomputed reports are
`/tmp/ipaai-verify-4124-metrics-{clean,random_noise,pgd}.json`.
The corpus roots, algorithm, counts, decisive numeric results and evidence
hashes above are the durable verification record.

**Final scope check:** only `docs/audits/VERIFICATION.md` changed. Original audit
SHA256 remains `698a7daa514942b272356af70db21e1f4faccc373d893ed058d554a1b9748fb8`.
The older remediation file in the active checkout was preserved; its newer
`main` version was read from the archive. No production code, tests, project
instructions, checkpoints or experiment artifacts were modified. Nothing was
staged, committed, merged or synchronized.
