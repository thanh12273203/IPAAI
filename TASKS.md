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
- Phase 11 single-frame patch infrastructure exists. A coverage/selection revision
  has completed Steps 1-2; broader strength confirmation, development attack
  evaluation, and Phase 12 remain pending.
- Phase 12 temporal patches and Phase 13 sanitization have not started.
- Step 3's verifier is fixed and its two completed jobs have been recovered.
  The remaining 28 jobs await restored CUDA access: the running kernel has no
  NVIDIA module. Resume the preserved study using its recovery continuation.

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

### Step 3: Broader Development Strength Confirmation - Waiting for CUDA

- [x] Select a predetermined sample across scenes and geometry conditions using
  clean information only; keep confirmation scenes separate from calibration.
- [ ] Start from 80 updates, RGB step 4/255, one random start, and scale 0.2.
  Compare 40 versus 80 updates and equal-mask random/gray controls.
- [ ] Treat scales 0.1, 0.2, 0.3, and 0.4 as separately labeled spatial budgets.
- [ ] Record objective gains, target survival, survivor errors, and pooled detection
  metrics; do not infer robustness from low eligibility or weak optimization.
- [ ] Synchronize the notebook walkthrough with the newly verified protocol.

Study: `patch-strength-development-20261015` under the corresponding
`logs/`, `outputs/`, and `data/adversarial/bevformer_r50_epoch16/` roots. The
immutable `logs/.../plan.json` selects eight calibration and four confirmation
observations per policy from disjoint scene pools, using only clean geometry
and associations. Previously attacked calibration/confirmation scenes are
excluded from the new confirmation pool. There are 30 unique base observations
across 18 scenes; policy-specific selections can use different targets.

Compare 40/80 updates at scale 0.2. Additional scales 0.1/0.3/0.4 use the first
two clean-selected observations per stage and policy at 80 updates and remain
separate spatial-budget checks. The 30 jobs run on GPUs 1 and 2. Completed jobs
are verified and reused on restart; interrupted jobs get new preserved attempts.
Finalization writes per-policy/stage comparisons and `decision.json`, including
control margins, survival, survivor errors, pooled metrics, and scale-dependent
target changes. A completed study can require review instead of confirming 80
updates. Do not mark this step complete until those reports have been reviewed.

Review on 2026-10-18: the front and paired calibration jobs at scale 0.2 with
40 updates each finished all eight scheduled observations, then failed in
the job verifier. Recomputed `AP_by_distance` keys are floats, while JSON-loaded
keys are strings. After JSON normalization, both reports' coverage and aggregate
metrics agree exactly. All 216 saved arm artifacts retain their recorded hashes
and passing RGB/prediction replay and outside-mask checks. There is no final
decision, 80-update comparison, confirmation result, or additional-scale result.

Recovery status:

- [x] Normalize recomputed metrics consistently with serialized reports; verify
  successful recovery, rejection of corrupted metrics/settings, and CUDA
  preflight behavior. All 61 adversarial tests pass.
- [x] Revalidate and adopt the two completed attempts without regeneration.
  Preserve their previous failure metadata and all existing report/artifact files.
- [x] Record the code change in `logs/.../plan-recovery-20261018.json`, linked by
  hash to the unchanged original plan. Retain the original source snapshot under
  `logs/.../recovery/`; all samples, attack settings, and decision rules are fixed.
- [ ] Restore GPU driver access, resume the remaining 28 jobs, then review the
  final comparisons and decision.

Recovery evidence: `outputs/.../recovery_verification.json`. Verification checked
16 frame reports, 216 artifact hashes, clean-survey identity, recorded replay
checks, and exact pooled metrics; no fresh model replay was performed. Host
preflight reports zero CUDA devices, no `/dev/nvidia*` nodes, and no NVIDIA module
for kernel `7.0.0-38-generic`, although four GPUs are visible on the PCI bus.
No remaining attacks started; the original coordinator failure log is preserved.

The notebook now uses revised selection APIs and reads the new study decision.
It keeps the preset provisional until confirmation passes; no cells were run.

After the administrator restores GPU driver access and CUDA is available, resume
with the continuation below. The two recovered jobs will be verified and reused:

```bash
PYTHONPATH=. venv/bin/python scripts/calibrate_patch.py \
  --plan-path logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/plan-recovery-20261018.json \
  --devices cuda:1 cuda:2
```

Previous calibration is historical evidence under the legacy paired policy:
`outputs/adversarial/bevformer_r50_epoch16/patch-calibration-development-20261014/decision.json`.

### Step 4: Full Development Localization Evaluation - Pending

- [ ] Add scene-level resume and measure runtime/storage before scaling up.
- [ ] Schedule all 1,205 development frames for planar-center and orientation
  experiments, with separately labeled front, all-camera, and paired conditions.
- [ ] Report whole-schedule and eligible-population metrics with matching clean
  baselines, explicit failures/disappearances, and independent denominators.
- [ ] Verify saved RGB, predictions, and aggregate replay before marking complete.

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

## Next Action

Restore GPU driver access, resume Step 3 with its recovery continuation, and
finish the remaining strength comparisons. Review the decision and notebook
settings before Step 4: resumable full development localization evaluation with
runtime/storage sizing. Do not launch Step 4 or Phase 12 while Step 3 remains
unverified.
