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
  Frozen-checkpoint attack-strength and GPU resource measurements remain pending.
- AUD-003 is implemented and awaits review, uncommitted: component factories
  preserve constructor options and reject unsupported ones with context; the
  generic training-config builder rejects unknown fields. Fresh and resumed
  BEVFormer environment metadata records effective optimizer group settings.
  Regression results and remaining validation boundaries are recorded in
  `docs/audits/REMEDIATION.md`.
- AUD-004 is implemented and awaits review, uncommitted: inference reconstructs
  direct and nested NuScenes subsets without changing their selected tokens or
  order. Chronological gaps reset memory; invalid ordering is rejected. Video
  selection uses represented scenes, while frozen attack creation continues to
  require the complete baseline population. Verification is recorded in
  `docs/audits/REMEDIATION.md`.
- AUD-005 is implemented and awaits review, uncommitted: generic distributed
  validation/test evaluation uses each sample once on rank zero, synchronizes
  model parameters and buffers, and shares global metrics across ranks. Training
  sampling and BEVFormer-specific evaluation remain unchanged. CPU and two-rank
  Gloo verification is recorded in `docs/audits/REMEDIATION.md`.

## Next Action

Review the uncommitted AUD-003 through AUD-005 changes before committing, then
follow the post-remediation experiment order below. Remaining audit investigations
and attack-strength measurements are not established by these implementation tests.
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
