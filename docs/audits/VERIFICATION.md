# Independent remediation verification — AUD-001 and AUD-002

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
