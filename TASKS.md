# TASKS.md - Current Phase Sub-Plans

## Working Rules

- Read this file and the applicable `AGENTS.md` instructions at the start of each
  work session. Check the working tree and referenced artifacts before acting.
- Maintain this file as the current sub-plan, not a transcript of every run.
  Update task status, dependencies, and the next action when they change.
- Keep durable architecture and coding rules in `AGENTS.md`, onboarding in
  `README.md`, and measurements in the corresponding report artifacts.
- Mark a step complete only after its implementation and relevant verification
  are complete. Distinguish code completion from real-data experiment completion.
- Preserve existing user edits and historical experiment artifacts. New selection
  policies define new experiments; do not relabel old results.

## Current Position

- Baseline training and the primary classification PGD evaluation are complete.
- Phase 11 coverage/selection revision Steps 1-3 are complete, including broader
  development strength confirmation. Step 4 full development localization
  evaluation is interrupted after a recorded worker failure; Phase 12 remains pending.
- Phase 12 temporal patches and Phase 13 sanitization have not started.
- Step 3 finished all 30 jobs and its decision is `confirmed`. The final reports
  and artifacts have been verified. Use the confirmed settings for Step 4.

## Phase 10: Pixel PGD Follow-Up

- [x] Complete the primary isolated-frame, front-camera classification corpus and
  replay verification; retain its frozen configuration and reports.
- [ ] Before a localization PGD corpus, audit clean-association eligibility and
  distinguish the existing global localization objective from a separately named
  camera-supported target objective. Do not silently change classification PGD.
- [ ] Evaluate burst/continuous protocols separately before making claims about
  attacked temporal memory.

Authoritative primary artifacts:
`outputs/adversarial/bevformer_r50_epoch16/pgd-primary-phase10-20261011-evaluation/`.

## Phase 11: Patch Coverage and Selection Revision

### Experiment Contract

- Primary `front`: select one clean-matched non-cone object with a nonempty
  `CAM_FRONT` patch; no second camera is required.
- Stress `all_cameras`: select one clean-matched non-cone object with support in
  any camera and patch all its eligible views; no front-camera gate is required.
- Comparison `paired`: search all clean-matched candidates for one object with
  front support and at least one other view; run front and joint arms on that
  same object. Recompute the front result for this paired target.
- Select deterministically from clean associations and geometry, never attack
  outcomes. Keep the full clean matching result before restricting targets.
- Keep matching distance, RGB bounds, spatial scale, equal-mask controls, and
  isolated clean history unchanged. Joint arms may cover greater total area.
- Retain an explicitly labeled legacy paired policy for historical compatibility.
  Do not combine different target policies or populations in one comparison.

### Step 1: Separate Eligibility and Target Selection - Complete

- [x] Enumerate clean-matched candidates and six-camera placements before selecting
  a target; avoid allocating full image masks for every candidate.
- [x] Implement independent front-only, all-camera, and paired selection policies.
- [x] Expose policy selection through the existing config and diagnostic CLI.
- [x] Record candidates, selection policy, and distinct missing-association,
  camera-support, empty-mask, and multi-view rejection reasons.
- [x] Make execution, summaries, and calibration comparisons respect each policy's
  actual arms; preserve old-report interpretation and reject mixed policies.
- [x] Verify target identity, deterministic selection, front-only/all-camera
  coverage, candidate searching, unchanged pixels/history, and replay.

Verification: geometry and CPU integration checks cover all revised policies,
rejection reasons, target identity, controls, and replay. Existing calibration
reports still reproduce their metrics and resolve to `legacy_paired`. The notebook
remains unexecuted and its historical example explicitly selects that policy.

### Step 2: Repeat the Development Coverage Survey - Complete

- [x] Survey all 30 development scenes without optimization under each policy.
- [x] Report frame/target coverage by scene, class, distance, camera count, actual
  patch area, and rejection reason. Projection support is not occlusion visibility.
- [x] Check that front-only eligibility retains the previous front-valid population
  and that paired selection retains previously valid paired opportunities.
- [x] Keep coverage counts distinct from optimized attacks and temporal tracks.

Completed survey: `patch-coverage-development-20261015` under the corresponding
`outputs/adversarial/bevformer_r50_epoch16/` and `logs/` roots. All four policies
share one clean chronological prediction pass over all 1,205 development frames.
`metrics.json` and the `coverage_*.csv` tables contain frame, candidate-object,
selected-target, and area breakdowns. `coverage_verification.json` verifies frame
hashes, identical historical clean predictions, retained historical populations
and target identities, placement areas, and table denominators. These are clean
eligibility measurements, not attack-success or temporal-track measurements.

### Step 3: Broader Development Strength Confirmation - Complete

- [x] Select a predetermined sample across scenes and geometry conditions using
  clean information only; keep confirmation scenes separate from calibration.
- [x] Start from 80 updates, RGB step 4/255, one random start, and scale 0.2.
  Compare 40 versus 80 updates and equal-mask random/gray controls.
- [x] Treat scales 0.1, 0.2, 0.3, and 0.4 as separately labeled spatial budgets.
- [x] Record objective gains, target survival, survivor errors, and pooled detection
  metrics; do not infer robustness from low eligibility or weak optimization.
- [x] Synchronize the notebook walkthrough with the newly verified protocol.

Study: `patch-strength-development-20261015` under the corresponding
`logs/`, `outputs/`, and `data/adversarial/bevformer_r50_epoch16/` roots. The
immutable `logs/.../plan.json` selects eight calibration and four confirmation
observations per policy from disjoint scene pools, using only clean geometry
and associations. Previously attacked calibration/confirmation scenes are
excluded from the new confirmation pool. There are 30 unique base observations
across 18 scenes; policy-specific selections can use different targets.

Compare 40/80 updates at scale 0.2. Additional scales 0.1/0.3/0.4 use the first
two clean-selected observations per stage and policy at 80 updates and remain
separate spatial-budget checks. All 30 jobs completed on GPUs 1 and 2. Completed jobs
are verified and reused on restart; interrupted jobs get new preserved attempts.
Finalization writes per-policy/stage comparisons and `decision.json`, including
control margins, survival, survivor errors, pooled metrics, and scale-dependent
target changes. The final review confirmed 80
updates under the predetermined mean-gain rule; this does not establish
optimization convergence or full-corpus robustness.

Final decision: `outputs/.../decision.json`, status `confirmed`. All 24 checks
passed across calibration and confirmation: mean objective gains at 80 updates
were no lower than at 40 and exceeded both equal-mask controls. Retain 80 updates,
RGB step 4/255, one random start, and scale 0.2. The 0.1/0.3/0.4 spatial budgets
remain separate checks; one scale-0.1 front observation selected a different target.

Post-run verification checked all 30 job reports, 108 frame-setting reports,
1,296 saved arm-artifact hashes and recorded replay/support checks, exact pooled
metrics, and the six comparison-report hashes. No fresh GPU replay was run during
this review. Of 432 optimized trials, 422 improved their objective and 10 were
ineffective; all scheduled trials remain in the reports alongside 864 controls.
Pooled detection metrics and survivor errors require separate interpretation:
passing the surrogate-gain rule does not mean every attack reduces mAP.

The JSON-key verifier failure was repaired and the two original completed jobs
were reused. The continuation preserves the original samples and attack settings:
`logs/.../plan-recovery-20261018.json`. Recovery and resume provenance remain in
`outputs/.../recovery_verification.json`, `logs/.../recovery/`, and
`logs/.../resume-environment-20261020.json`. The resumed study took about 3 hours
6 minutes, including finalization. The notebook describes the confirmed preset
and validates it against the saved decision; no cells were run.

Previous calibration is historical evidence under the legacy paired policy:
`outputs/adversarial/bevformer_r50_epoch16/patch-calibration-development-20261014/decision.json`.

### Step 4: Full Development Localization Evaluation - Interrupted

- [x] Add scene-level resume and measure runtime/storage before scaling up.
- [x] Schedule all 1,205 development frames for planar-center and orientation
  experiments, with separately labeled front, all-camera, and paired conditions.
- [ ] Report whole-schedule and eligible-population metrics with matching clean
  baselines, explicit failures/disappearances, and independent denominators.
- [ ] Verify saved RGB, predictions, and aggregate replay before marking complete.

Run: `patch-localization-development-20261021` under the corresponding `logs/`,
`outputs/`, and `data/adversarial/bevformer_r50_epoch16/` roots. The frozen
`logs/.../plan.json` references the confirmed Step 3 decision, clean survey,
checkpoint identity, code fingerprints, and all 90 scene-policy jobs. Each policy
scores all 1,205 frames with isolated clean history; ineligible frames stay clean.
The expected eligible populations are 931 front, 1,147 all-camera, and 469 paired.
These imply 6,032 optimized localization trials plus 12,064 equal-mask controls.

Scene-level resume verifies completed reports, artifact hashes, clean-survey
identity, target placements, sample-derived seeds, replay flags, and recomputed
metrics before reuse. Interrupted attempts are preserved and restarted from frame
zero. A coordinator lock prevents concurrent resumes; any worker failure stops
the remaining workers. CPU integration checks exercise interruption, reuse,
corruption rejection, localization-only arms, and both metric denominators.

The implemented finalizer will write separate `front-metrics.json`,
`all_cameras-metrics.json`, and `paired-metrics.json` reports plus a `metrics.json`
index. Each policy report contains whole-schedule and eligible-population metrics
with its own clean baseline, survivor errors, and explicit disappearances. The
reporting implementation is tested; final real-data reports remain pending.
Saved RGB/prediction replay is checked during generation, followed by artifact
verification and aggregate recomputation during scene and corpus finalization.

Measured calibration timings give a full-run estimate of about 65 hours on two
GPUs, including a 30% runtime margin, with about 26 GiB of artifacts/reports using
a 2x storage margin. Scene startup and clean passes are included; failed attempts
and cluster contention can increase these estimates. The study runs in tmux
session `patch-development` on GPUs 1 and 2. Monitor `logs/.../status.json`,
`jobs/`, and worker logs; do not start a second coordinator while it is active.

The coordinator recorded a worker failure and is no longer active as checked on
2026-10-23. Failure diagnosis and restart remain pending. The audit corrections
change pinned source files: run any legacy resume from the original `e0a5481`
source snapshot with the same data and artifact paths; do not bypass hash checks.

Resume from that original source checkout with:

```bash
PYTHONPATH=. venv/bin/python scripts/evaluate_patch.py \
  --plan-path logs/adversarial/bevformer_r50_epoch16/patch-localization-development-20261021/plan.json \
  --devices cuda:1 cuda:2
```

## Phase 12: Temporal Patches and Frozen Evaluation Corpus - Pending

1. Select at attack entry and track instance tokens; recompute placements without
   requiring two cameras at every timestamp. Record support gaps without silently
   switching objects or resetting contaminated memory.
2. Keep geometry eligibility separate from localization-objective availability.
   An attacked detection disappearing must not itself terminate the attack.
   Specify texture fallback when no clean query association is available.
3. Implement framewise reoptimization and separately labeled persistent textures.
   Keep the initial attack causal; no optimization over future evaluation frames.
4. Verify burst/continuous state commitment, clean warmup, gaps, and recovery.
   Report tracks, attackable timestamps, gap lengths, and recovery separately.
5. Freeze development-selected settings, generate the held-out evaluation corpus,
   verify replay, and export camera/BEV comparison videos.

## Phase 13: Sanitization and Adaptive Evaluation - Pending

1. Verify identity sanitization with independent temporal state per comparison arm.
2. Integrate the real sanitizer using inference-available inputs only.
3. Compare clean, adversarial, sanitized-adversarial, and sanitized-clean results.
4. Evaluate adaptive attacks on the defended pipeline before claiming adaptive
   white-box robustness.

## Audit Remediation: AUD-001 through AUD-005

- Restored the explicit `full` decoder gradient policy for PGD and patch attacks
  from `/tmp/ipaai-aud001` into the main checkout after an accidental discard.
  Default training and
  historical attack configurations preserve decoder reference detachment.
- Regression checks cover finite-difference derivatives, identical forward
  values, six-camera input gradients, fixed temporal history, provenance,
  incompatible-policy rejection, and training compatibility. Details and test
  results are in `docs/audits/REMEDIATION.md`.
- Corrected AUD-002 by restoring best inference weights only at training end,
  after the coherent latest checkpoint is saved. Further training or resumable
  saves require reloading coherent state. Terminal BEVFormer callback state is
  preserved; continuing deliberately requires explicitly resetting its stop/wait
  fields after loading. CPU and two-rank Gloo regressions verify the lifecycle.
- AUD-001 and AUD-002 were subsequently committed; independent review details
  are in `docs/audits/VERIFICATION.md`. No existing attacks were regenerated.
  Frozen-checkpoint strength confirmation remains pending; the clean gate and
  short GPU resource benchmarks below are complete.
- AUD-003 is implemented: component factories
  preserve constructor options and reject unsupported ones with context; the
  generic training-config builder rejects unknown fields. Fresh and resumed
  BEVFormer environment metadata records effective optimizer group settings.
  Regression results and remaining validation boundaries are recorded in
  `docs/audits/REMEDIATION.md`.
- AUD-004 is implemented: inference reconstructs
  direct and nested NuScenes subsets without changing their selected tokens or
  order. Chronological gaps reset memory; invalid ordering is rejected. Video
  selection uses represented scenes, while frozen attack creation continues to
  require the complete baseline population. Verification is recorded in
  `docs/audits/REMEDIATION.md`.
- AUD-005 is implemented: generic distributed
  validation/test evaluation uses each sample once on rank zero, synchronizes
  model parameters and buffers, and shares global metrics across ranks. Training
  sampling and BEVFormer-specific evaluation remain unchanged. CPU and two-rank
  Gloo verification is recorded in `docs/audits/REMEDIATION.md`.
- AUD-003 through AUD-005 are committed in `d883b3f`. Their implementation tests
  do not close the remaining scientific validation items below.

## Next Action

The focused 80-step full-gradient PGD check completed generation for all 12
preselected development observations (eight calibration, four confirmation),
including the sweep's generation-time replay checks. Compare
its saved results against the verified detached 80-step records, keeping the two
sample groups separate. The user will decide whether to regenerate the full PGD
corpus after this check; do not launch corpus generation automatically. The broad
patch calibration matrix remains deferred.
Separately, diagnose the Phase 11 Step 4 worker failure before resuming its frozen plan
from the original source snapshot. Review all three policy reports and verification
results after generation finishes before marking the step complete. Phase 12
temporal attacks follow Step 4 and have not started.

## Post-Remediation Experiment Order

1. Finish the implementation fixes and their regression verification.
2. Verify the existing detector checkpoint and clean evaluation. Keep its weights
   unless a confirmed training defect or an intentional training-contract change
   establishes a need to retrain.
3. Compare the legacy `detached` and corrected `full` attack gradients and attack
   strength on development scenes, with the detector and comparison population fixed.
4. Recalibrate PGD and patch settings where needed, including patch iteration
   count and step size, before freezing the corrected attack configuration.
5. Regenerate final attack corpora using the corrected gradient policy and frozen
   development-selected settings. These attacks optimize observations against
   the frozen detector; they do not retrain detector weights.
6. Verify saved-artifact replay and complete the planned independent inference
   verification before reporting final corrected robustness results.

Keep existing corpora as explicitly labeled historical results until replacements
are validated. Successful replay alone does not establish attack strength. This
sequence records the plan; it does not launch experiments or approve detector
retraining automatically.

## Remaining Audit Checklist

Implementation fixes and empirical verification are separate milestones. In
particular, AUD-001's corrected derivative is implemented and short real-data
checks show different gradients/outcomes, but its broader effect on PGD and patch
attack strength remains unverified. Lower implementation severity
does not eliminate uncertainty about the scientific conclusions.

- [x] Review the implemented fixes and verify the frozen checkpoint's identity,
  clean predictions, target population and temporal protocol before new attacks.
  The clean prediction check covers four fixed development observations, with
  chronological clean history; this is not a full 6,019-frame metric rerun.
- [ ] AUD-001 / AUD-012: complete focused development checks below, measuring
  the real effect of `full` versus `detached` gradients and sensitivity to attack
  schedules, step sizes and restarts. Freeze revised settings before regeneration.
- [ ] AUD-013: add independent patch replay through the existing corpus/CLI
  interfaces before generating the replacement corpus. Verify it first on a
  small development artifact set, then run fresh-process verification on the
  completed replacement corpus. Keep optimization and replay separate.
- [ ] AUD-006: investigate raster/projection conventions using independent
  landmarks and calibrated observations. Preserve frozen preprocessing unless
  evidence warrants an explicitly versioned change.
- [ ] AUD-011: establish official evaluator parity before official benchmark
  claims. Until then, retain diagnostic metric labels and use the same protocol
  for clean/attacked comparisons; do not fabricate missing NDS components.
- [ ] AUD-007 through AUD-010: reconcile documentation for temporal averaging,
  architecture/experiment differences, metric-center loss units and adapted
  attack objectives. Preserve the intentional implementations; alternative
  choices are separate experiments, not automatic repairs.

### Immediate Deliverable: AUD-001 / AUD-012 Development Study

Status: preparation and initial calibration comparison are complete. The broad
study below records the original audit proposal; its unexecuted schedule matrix
is deferred by the scope review. Preserve immutable manifests/results as
historical evidence. The focused 80-step PGD check below is the current next step;
no additional experiments were launched during the scope review.

- [x] Pin checkpoint, source revision, gradient policy, precision, seeds and
  development partition. Use only the 30 development scenes; do not tune on the
  120 evaluation scenes. Historical development use must remain disclosed.
- [x] Freeze a small scene-disjoint calibration/confirmation schedule. Frozen
  selection: PGD uses two frames from each of four calibration and two confirmation
  scenes (12 observations). Patches use four calibration and two confirmation
  eligible observations per policy (`front`, `all_cameras`, `paired`). Reuse
  clean coverage/association records to select and name exact tokens and targets.
  Include historically weak attacks as a labeled calibration stratum, selected
  before new results; do not select confirmation cases by attack outcome.
- [ ] Compare `detached` and `full` at identical existing settings first. PGD:
  classification, CAM_FRONT, epsilon 5/255, step 0.5/255, 20 iterations, one
  restart, matching the broader development selection. Patches: planar-center
  and orientation objectives, scale 0.2, step 4/255, 80 iterations, one restart.
  Preserve per-policy targets, masks, initial perturbations/textures and clean
  temporal history. Keep the two arms of `paired` tied to the same object.
  Calibration portion is complete; the reserved confirmation portion remains
  pending and this checkbox stays open until both portions are verified.
- [ ] Record gradient finiteness, magnitude, direction agreement, image support,
  identical pre-attack predictions and unchanged weights/history. Measure paired
  objective trajectories and final detection outcomes; a derivative check alone
  does not establish stronger attacks or convergence.
- [ ] **Deferred:** on calibration samples, stage longer schedules before a broad parameter
  search: PGD 20/40/80; patches 80/160/320. At the selected long schedule, compare
  half/base/double step sizes and one versus three independent restarts. Avoid
  a full Cartesian sweep. Keep epsilon and patch scale fixed: larger perturbation
  budgets do not demonstrate better optimization at the original threat model.
- [x] Before examining new attack results, freeze practical tolerances for late
  objective improvements, restart wins and detection-outcome changes, plus the
  maximum run budget. If gains exceed those tolerances, report unresolved strength
  rather than declaring convergence or silently expanding the sweep. Preserve
  ineffective attacks and outliers, not only successful or surviving targets.
- [ ] Confirm the selected setting on the reserved development scenes. Report
  target disappearance separately from survivor-only center/orientation errors,
  alongside paired objective gains, random/gray controls, runtime and pooled
  detection metrics. Small-sample mAP is descriptive, not a final robustness claim.
  Keep camera-policy populations separate. State whether regeneration is required
  for corrected-gradient results; retain legacy artifacts under their original labels.

### Compute-Estimation Gate

- [x] Inventory reusable reports and time a minimal representative calibration
  sample for each attack/camera policy under both gradient policies, after the
  clean-checkpoint gate. Measure startup/history reconstruction, per-update time,
  final inference, artifact I/O, peak VRAM and generation-time replay overhead on
  the intended GPU. Fresh independent replay remains an estimated allowance.
  Existing detached timings are context, not a measured full-gradient estimate.
- [x] Report stage-by-stage GPU-hours, wall time, storage and peak memory. Use
  `sum(observations * iterations * restarts * seconds_per_update)` by objective,
  camera arm and gradient policy, then add measured non-optimization overhead.
  Include a 30% planning margin; estimate two-GPU wall time from the assigned
  jobs and measured throughput, not an assumed perfect 2x speedup.
- [x] For the proposed initial policy comparison, budget 480 PGD updates
  (`12 * 2 policies * 20`) and 7,680 patch updates
  (`6 observations * (1 front + 1 all-camera + 2 paired arms) * 2 objectives * 2 gradient policies * 80`). These are work counts, not runtime measurements;
  controls, clean history, output inference and replay are additional work.
- [x] Estimate the staged calibration and confirmation costs separately and
  finalize a bounded execution manifest before scheduling them. Reuse existing
  diagnostic/calibration helpers and one study manifest/report, avoiding another
  collection of disposable sweep YAML files. Stop after each gate for review of
  evidence and resource use; do not start a full replacement corpus automatically.

### Preparation Evidence and Execution Boundary

Study name: `audit-strength-preparation-20261023`, under the corresponding
`outputs/`, `logs/` and `data/adversarial/bevformer_r50_epoch16/` roots.
`outputs/.../plan.json` was frozen before the new gradient/attack measurements;
it pins checkpoint SHA256, revision `d883b3f`, all `src/` hashes, exact tokens,
patch targets, source reports, precision, seed, variants and decision thresholds.
The original runner hash remains recorded; its Python snapshot was removed
from `logs/` at the user's request.
`scripts/prepare_attack_study.py` provides preparation, clean-gate, benchmark and
estimate commands through existing inference/attack APIs; it does not launch
the longer strength study.

`clean_gate.json` verifies the frozen 6,019-token population and exact historical
clean predictions on four development observations. Both gradient policies give
bitwise-identical forward outputs, and the model state remains unchanged.
One front-image gradient comparison measures cosine agreement 0.9357 and a
relative L2 difference of 0.3721. These are derivative diagnostics, not an
attack-strength conclusion or grounds for detector retraining.

The two `benchmark-cuda-*.json` reports contain 16 completed 2/6-step trials
covering both policies for PGD and each patch camera condition. `verification.json`
records artifact hashes, generation-time replay/support checks and matched
targets, initialization, controls and history. Independent patch inference
replay remains AUD-013 work. Confirmation scenes were not benchmarked; their
prior historical development use is disclosed in the plan.

`estimate.json` bounds 44 jobs and 100,640 gradient updates, including the
worst-case distinct confirmation recipes. Estimated generation plus fresh replay
is 45.41 GPU-hours / 33.04 wall hours with the measured two-worker assignment,
including 30% time margin. Artifact allowance is 4.96 GiB with a 2x storage margin;
measured peak memory is 6.77 GiB allocated / 7.16 GiB reserved. The 48 GPU-hour
cap leaves little headroom. These short-trial extrapolations must be checked at
the first full-length comparison before longer runs. The calibration comparison,
additional calibration and confirmation stages estimate 2.04, 22.84 and 8.15 wall
hours respectively, including their replay allowances.

Predeclared practical thresholds are median objective improvement at most 1%,
every-case improvement at most 5%, survivor center/orientation changes at most
0.1 m / 0.02 rad, no new disappearance, and descriptive paired mAP decrease at
most 0.005. Objective normalization uses `max(abs(reference), 0.001)`. Check each
objective/camera policy separately; any exceedance leaves optimization
sufficiency unresolved. Full-strength comparisons, independent replay, revised
setting selection and replacement corpus generation remain incomplete.

### Initial Gradient-Policy Comparison — Complete

Execution name: `audit-gradient-comparison-20261024`, using the matching
`logs/`, `outputs/` and `data/adversarial/bevformer_r50_epoch16/` roots.
The resolved `logs/.../plan.json` references the immutable preparation manifest
and adds eight jobs: PGD and three patch policies, each under detached/full
gradients. This calibration stage contains 5,440 gradient updates: 320 PGD and
5,120 patch. Confirmation observations are excluded. GPUs 1 and 2 retain their
benchmarked assignments; estimated stage wall time is about two hours.

- [x] Add orchestration through existing PGD/patch APIs, resolved configurations,
  runner/source hashes, coordinator locking and job status. The original Python
  snapshot was subsequently removed from `logs/`.
- [x] Verify the eight-job schedule and settings against the frozen study; reject
  a modified execution plan before GPU execution. Existing focused PGD resume
  and patch diagnostic/control/replay regressions pass (two tests).
- [x] Launch the initial comparison in tmux `audit-gradient`.
- [x] Complete and verify all eight jobs and their paired comparisons.
- [x] Review detection outcomes, late objective gains and measured resource use;
  defer the broad sweep in favor of the focused PGD check below.

The runner reuses completed jobs only after verifying settings, sample identity,
saved artifact hashes and recomputed metrics. Partial attempts are preserved;
a failed worker stops its peer. Failed-attempt time is retained in job history.
Reports keep distinct camera-policy populations and target disappearances.
Independent patch inference replay remains pending; existing generation-time
checks do not close AUD-013.

Completed reports remain in `logs/.../status.json`, `jobs/*.json`, worker logs
and `outputs/.../comparison.json`. Python source snapshots and their obsolete
resume command were removed. Existing immutable provenance retains its original
hashes and historical paths; the deleted runner entry point is no longer
available. Do not bypass source checks or rewrite the historical plan to resume
it with changed code. Future plans reference the script in `scripts/` and record
its hash and Git revision, without copying executable code into `logs/`.

Completion check: all eight jobs succeeded on their first attempts. GPU 1's
PGD/front queue finished in 30.18 minutes and GPU 2's all-camera/paired queue in
65.64 minutes; total coordinator wall time was 65.90 minutes. Generation used
1.60 GPU-hours with no failed-attempt time. The revised full-study projection is
44.52 GPU-hours, still within the frozen 48 GPU-hour cap. The initial stage is
complete; the full AUD-001/AUD-012 study and independent replay remain open.
Before removal, the original runner's CPU `verify-comparison` command passed during the
completion check, including hashes, recomputed metrics and paired invariants.
This did not rerun independent GPU inference.

### Focused Follow-Up After Scope Review

The correction preserves the documented attack contract: resized RGB budgets,
final-decoder classification PGD, fixed clean associations for patch localization,
six-camera fusion, fixed clean history, frozen detector weights, and equal-support
controls. `full` only retains current-frame decoder reference derivatives.
The experiment scope, not the threat model, had expanded unnecessarily.

The original 44-job estimate was about 45 GPU-hours, of which roughly 43 were
patch experiments and 2.46 were PGD. It was not a PGD regeneration estimate.
The completed corpus used 80-step PGD, whereas the recent eight-frame comparison
used the development baseline of 20 steps. Do not label that result as a direct
comparison of the corpus configuration. Full-gradient PGD objectives were still
improving during the final quarter of the 20-step runs. Patch outcomes were mixed
across objectives/policies; stronger surrogate gains do not guarantee lower mAP.

- [x] Locate and verify the 12 selected observations in the historical
  `pgd-primary-phase10-20261011-development/half_80/records.json`: record/history
  hashes, detector identity, clean predictions, history, targets, image hashes
  and saved perturbation hashes match the frozen selection.
- [x] Prepare a separately versioned focused run using 80-step `full` PGD,
  epsilon 5/255, step 0.5/255, one random start, CAM_FRONT and isolated clean
  history. Keep the same eight calibration/four confirmation observations.
  Compare against the verified detached 80-step records; require matching clean
  predictions, random controls and initialization before pairing results.
- [ ] Generate and verify these 12 observations (960 updates). The conservative
  current estimate is about 26 minutes on one GPU, including 30% margin and
  generation-time replay, excluding separate independent replay. The historical
  selected 80-step trials used about 11 minutes excluding setup/history.
- [ ] Review per-observation gains, controls, diagnostic metrics, late trajectories
  and replay. If materially insufficient, investigate a small declared subset;
  do not automatically run the deferred matrix or claim convergence.
- [ ] Freeze the explicitly labeled full-gradient configuration and estimate new
  PGD corpus generation/replay separately before launching it. Preserve the
  legacy corpus. PGD regeneration changes observations, not detector weights.
- [ ] For patches, reuse the completed 80-step comparisons, confirm that preset
  on reserved samples, and add only evidence-driven strength probes. Complete
  AUD-013 before replacement patch-corpus generation. Temporal patches and
  sanitizer experiments remain later phases.

Review evidence and deleted-file hashes:
`outputs/adversarial/bevformer_r50_epoch16/audit-gradient-comparison-20261024/scope_review.json`.
AUD-012 remains open: a practical fixed-budget comparison does not establish
optimization convergence. No old decision thresholds or manifests were changed.

### Focused 80-Step PGD Check — Generation Complete; Paired Review Pending

Run: `pgd-full-gradient-check-20261024`; tmux `pgd-full-check`, GPU 1.
Configuration: `configs/adversarial/pgd_full_gradient_check.yaml`, consumed by
existing `scripts.generate_adversarial sweep`. No attack or detector code changed.
The twelve-observation schedule and 960 updates passed preflight against the
frozen selection; source/checkpoint hashes and legacy delta evidence match.
The resolved plan is `logs/adversarial/bevformer_r50_epoch16/pgd-full-gradient-check-20261024-plan.json`.
Only metadata/logs are saved under `logs/`; no Python source copies are created.

Monitor the matching `.console.log` beside that plan, then the run directory's
`status.json` and `progress.json`. Results go to the corresponding `outputs/`
run and saved observations to `data/adversarial/`. Generation-time RGB/prediction
replay is built into the sweep. After completion, review calibration and
confirmation metrics, matched controls/initialization, objective traces and
replay evidence before any full-corpus decision. The existing sweep resume
option verifies saved trials if interruption requires continuation.

Measured existing full PGD evaluation corpus: 120 scenes, 4,814 keyframes,
29,046,234,077 bytes (27.05 GiB / 29.05 GB) under
`data/adversarial/bevformer_r50_epoch16/pgd-primary-phase10-20261011-evaluation/`.
This includes 4,814 compressed perturbation/control archives and metadata;
original nuScenes images are reused. Outputs/logs add approximately 11.3 MB.
A corrected full corpus would require additional storage; compression may differ.

Cleanup: removed the 13 explicitly approved obsolete log folders (46.49 MiB).
Corresponding `outputs/` and `data/adversarial/` artifacts, frozen source metadata,
checkpoint and current-run plan remain intact. During cleanup, the focused PGD
run reported `complete` with all 12 trials saved. Legacy/full paired review is
still pending; no full-corpus regeneration was launched.

Output cleanup: removed standalone `patch-geometry-phase11`,
`patch-verification-phase11` and `patch-scenes-phase11` diagnostics. Retained
calibration outputs because frozen decisions and coverage-verification reports
reference their evidence; retained audit preparation, current/legacy PGD results
and patch workflow outputs. All other output files were verified unchanged.
