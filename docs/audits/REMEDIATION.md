# Audit Remediation — Active Register

Original findings remain unchanged in [AUDIT_REPORT.md](AUDIT_REPORT.md).
Current execution order and artifact pointers are in [TASKS.md](../../TASKS.md).
Do not treat old proposed work or historical status text as current instructions.
The scope decisions below supersede historical patch and AUD-006 implementation
plans when merging debugging branches; do not restore that work without a new
explicit user request.

## Completed or Intentional Findings

AUD-001–005 implementation fixes are committed and independently reviewed in
[VERIFICATION.md](VERIFICATION.md). AUD-001's empirical consequences remain
part of AUD-012 below. No evidence currently requires retraining the detector.

| Finding | Disposition | Commit SHA |
| --- | --- | --- |
| AUD-001 | Explicit full attack gradients; preserve training detach and forward values | `d6174e7` |
| AUD-002 | Coherent resumable state separated from terminal best inference weights | `d6174e7` |
| AUD-003 | Reject unsupported configuration; retain valid options/effective metadata | `d883b3f` |
| AUD-004 | Preserve direct/nested subset identity and chronological loading | `d883b3f` |
| AUD-005 | Generic DDP evaluation counts each sample once | `d883b3f` |

AUD-007, AUD-008 and AUD-010 are intentional choices: official-code-style mean
aggregation, documented architecture variants and adapted attack objectives.
AUD-009 is intentional versioned metric-center loss with stale specification
wording. Concise documentation reconciliation remains. Preserve current numerical implementations.

## Remaining Findings and Verification Status

P1 means required before the affected scientific claim; P2 is scoped verification
infrastructure; P3 is investigation/documentation without an established defect.

| Finding ID | Assessment | Priority | Proposed correction | Required regression tests | Current status | Commit SHA |
| --- | --- | --- | --- | --- | --- | --- |
| AUD-006 | Integer-center convention offset; frozen direct scaling intentional | P3 | Retain existing geometry; no correction planned | Existing projection coverage retained | Correction declined after small mixed clean-development changes; experiment code/tests/artifacts removed by user request | |
| RGB-range follow-up | Confirmed FP32 resize roundoff rejects valid uint8 inputs | P2 | Clamp the bilinear resize result to its source range; keep observation normalization strict | Saturated resize bounds, strict invalid-input rejection and real-data integration | Resolved; independently accepted at high confidence; 218 passed, 3 CUDA cases skipped across the auditor's CPU suites | `4124fd8` |
| AUD-011 | Intentional diagnostic metrics; official parity unverified | P1 before official benchmark claims; otherwise P3 | Keep diagnostic labels; separately validate official export/filtering/frames | Same-population official evaluator comparison | Parity pending; NDS/mAVE/mAAE unavailable | |
| AUD-012, including AUD-001 empirical impact | Confirmed evidence gap; attack sufficiency unverified | P1 before robustness/convergence claims | Bounded development confirmation with corrected gradients; freeze settings before regeneration | Paired histories/controls/seeds; objective trajectories; detection outcomes; evidence-driven schedule probes | Full-gradient PGD generation/replay complete and selected for sanitization; convergence remains unverified; patch/localization branch removed | |
| AUD-013 | Historical patch replay finding; affected branch removed by request | Retired | No implementation work remains in active scope | Classification PGD replay must remain unchanged during removal | Previous verification is historical; patch code and dedicated artifacts removed, no integration pending | |

## Active Evidence and Decisions

The separate RGB failure reproduces on saturated uint8 images: small-resolution
FP32 bilinear outputs reach `1 + 3 * float32_epsilon`. Clipping occurs only in
`resize_rgb`, before perturbations; `normalize` still rejects even tiny externally
supplied violations. In-range resize values and intrinsic matrices are unchanged.
The 2026-10-30 independent review of committed `4124fd8` passed 213 relevant
CPU regressions and five real-data integration cases (three CUDA skips and ten
explicit exclusions). Two new bounds cases failed against the parent revision.
Earlier two-frame GPU replay is implementation-agent evidence, not an independent
full-corpus GPU check. AUD-006 remains declined and AUD-013 retired.

The detector is the frozen epoch-16 checkpoint; SHA256
`62771c91952ad4524107ab3e71d370b439202484152ac6dc5d11236a574fe4fb`.
Its weights, preprocessing, matching, label filtering and temporal contract stay
fixed. Full gradients retain current-frame decoder reference derivatives only;
clean forward values are unchanged and historical BEV remains detached.

The isolated corpus retained for audit history is `pgd-full-gradient-evaluation-20261024`: CAM_FRONT
classification, epsilon 5/255, step 0.5/255, 80 iterations, one random start,
seed 42, FP32, isolated clean history. Generation and independent replay completed
for all 120 evaluation scenes / 4,814 frames. Final diagnostic mAP is 0.283382
clean, 0.281008 random noise and 0.083919 PGD. The historical detached corpus
reports 0.080531 PGD. Correct derivatives do not guarantee a lower mAP at a
fixed optimization budget; neither result establishes convergence.

The active evaluation plan now uses continuous PGD only, with
`pgd-continuous-evaluation-20261103-213437` as the primary sanitizer corpus.
Its generation/replay is complete; each comparison arm carries its own history.
This protocol decision does not change the audit evidence below, detector
weights, saved isolated artifacts, or gradient fixes. Isolated evaluation is
unscheduled; existing isolated results remain diagnostics with their original
provenance. Continuous bare-detector attacks still do not establish adaptive
robustness of the defended pipeline.

Authoritative `metrics.json` and `replay_verification.json` are under
`outputs/adversarial/bevformer_r50_epoch16/pgd-full-gradient-evaluation-20261024/`.
The parent log plan and execution record retain source hashes and verification
provenance. Preserve shards referenced by canonical attack records.

The auditor hashed all 4,814 perturbation archives and exactly recomputed saved
clean/noise/PGD metrics. This validates saved artifacts, not current-revision GPU
inference. Generation used `7d217fb` with dirty source; preserve its original
hashes and certificates. Full-corpus GPU replay subsequently passed all 4,814
frames in `identity-full-replay-20261030-210741`: exact identity behavior and
exact pooled clean/noise/PGD metric equality with the historical report. The
69 adversarial/metric regressions also passed. On 2026-10-31, report bindings,
complete sample order, current implementation hashes and unchanged historical
reports were rechecked. See `TASKS.md` for artifact paths. This is implementation-
agent verification of the recorded source hashes, not a new independent audit
or evidence of attack convergence or real sanitizer efficacy.

## Scope Decision

The verified full-gradient classification PGD corpus is the sanitizer baseline.
Patch/localization code, configuration, tutorial cells and dedicated artifacts
are removed by user request; patch/localization and temporal-patch work is cancelled,
not awaiting implementation or integration. Phase 13 identity processing and
full replay are verified; real sanitizer integration is next. Optional
burst/continuous classification PGD remains available. AUD-012 still limits
worst-case/adaptive robustness claims.

Classification-PGD compatibility and mixed PGD provenance are preserved.
Keep inert legacy PGD metadata such as `localization_match_distance` and empty
`localization` report fields for saved-corpus compatibility. Ordinary detection
localization metrics remain supported. AUD-012 does not authorize reopening the
cancelled patch study; AUD-013 is retired with its affected branch.
Historical audit/verification documents are unchanged;
references there to deleted patch payloads no longer support replay. Removing the
branch does not fix its historical projected-mask limitation or certify its results.
No patch source integration or commit remains pending.

AUD-006's pixel-center experiment, opt-in API/CLI, dedicated tests, configuration
and generated reports/logs were removed by user request. The original direct-scaling
geometry remains; the convention offset is a known limitation, not a repaired defect.
Do not restore the correction when merging. The independent RGB-range clamp and
strict normalization regression tests are retained. Neither this rollback nor patch
retirement requires detector retraining or regeneration of the existing PGD corpus.
