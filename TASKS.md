# TASKS.md — Active Work

Read this file and `AGENTS.md` each session. Keep this file limited to current
work, dependencies and decisions. Audit status is in
[REMEDIATION.md](docs/audits/REMEDIATION.md). Do not change historical artifacts
or claim experimental completion from implementation tests alone.

## Current Position

The epoch-16 detector is frozen. AUD-001–005 implementation corrections are
verified; no detector retraining is justified by the current evidence. Corrected
attacks explicitly use full current-frame decoder gradients with detached history.
The historical detached-gradient corpora remain separately labeled.

RGB resize roundoff is corrected; strict normalization remains intact. The three
real-data integration failures now pass, and sampled frozen-PGD replay is verified.

The user selected the verified full-gradient classification PGD corpus as sufficient
for the next sanitization stage. Patch/localization attack code and dedicated
artifacts are removed by user request. Phase 13 identity sanitization
is next. Optional temporal PGD is not a prerequisite. No new attack run is queued.

## Completed PGD — Preserve Its Artifacts

- Run: `pgd-full-gradient-evaluation-20261024`; completed on GPUs 1/2.
- Population: 120 frozen evaluation scenes / 4,814 frames; each worker owns
  60 complete scenes / 2,407 frames.
- Recipe: CAM_FRONT classification, resized 450×800 RGB, epsilon 5/255,
  step 0.5/255, 80 updates, one random start, seed 42, FP32, full gradients,
  isolated clean chronological history; frozen detector weights.
- Config: `configs/adversarial/pgd_full_evaluation.yaml`.
- Roots: matching run names beneath `logs/adversarial/bevformer_r50_epoch16/`,
  `outputs/adversarial/bevformer_r50_epoch16/`, and
  `data/adversarial/bevformer_r50_epoch16/`.
- Monitor parent `status.json`, `worker-*.console.log`, and
  `shards/worker-*/progress.json`. The parent console is the sibling
  `<run>.console.log`. `plan.json` pins source hashes and exact schedules;
  `execution.json` records command, revision, tests and estimates.
- Independent worker replay and global metric pooling passed for all 4,814
  frames. Canonical `metrics.json` and `replay_verification.json` are published.
- Preserve the shard directories after merging: canonical records reference
  their archives. Keep the historical 27.05 GiB corpus intact.

## Next Active Work — Phase 13

1. [ ] Implement the inference-only observation-processing interface and identity
   adapter; verify unchanged pixels, predictions, temporal state and paired metrics
   on saved PGD. Use the frozen epoch-16 attack checkpoint, not best-save transfer
   weights, for quantitative comparisons.
2. [ ] Integrate the real sanitizer with inference-available inputs only; tune on
   the 30 development scenes. Verify available full-gradient development artifacts
   before use; the 120-scene evaluation corpus must not become tuning data.
3. [ ] Compare clean, attacked, sanitized-attacked and sanitized-clean observations
   with identical schedules, decoding and the declared isolated clean prehistory.
   Report recovery, benign cost, runtime and diagnostic detection metrics.
4. [ ] Only if temporal-memory claims are needed, verify burst/continuous
   classification PGD on development scenes, then freeze a separate evaluation
   protocol. Use independent arm histories; isolated perturbations are not a
   substitute for attacks optimized against attacked history.
5. [ ] Before adaptive white-box robustness claims, attack the complete
   sanitizer-plus-detector pipeline. Saved bare-detector PGD initially measures
   non-adaptive recovery only.

## Retired Attack Branch

Patch/localization implementations, tutorial cells and dedicated data/log/output
artifacts are removed. Retained mixed audit metadata still documents historical
experiments; its patch payloads are no longer replayable. Classification PGD and
its saved schemas are preserved.
The historical audit report remains unchanged for the user's later review.

## Remaining Scientific Boundaries

- AUD-012: finite-budget degradation does not establish worst-case robustness;
  schedule/restart sufficiency remains unresolved. Tune on development only.
- AUD-006: geometry correction declined after a small mixed clean-development
  result. The experiment is removed by user request; retain frozen direct scaling.
- AUD-011: metrics are local diagnostics, not official nuScenes parity. NDS,
  velocity and attribute metrics remain unavailable for this checkpoint.
- Reconcile remaining specification wording with intentional mean aggregation,
  actual frozen architecture, metric-center loss and adapted attack objectives.
  Do not turn documentation discrepancies into unrequested numerical changes.

## Deferred Work

- Revised Phase 12 burst/continuous classification PGD: optional development-first
  extension, not a launch instruction or a prerequisite for Phase 13.
