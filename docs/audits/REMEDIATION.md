# Audit Remediation — Active Register

Original findings remain unchanged in [AUDIT_REPORT.md](AUDIT_REPORT.md).
Current execution order and artifact pointers are in [TASKS.md](../../TASKS.md).
Do not treat old proposed work or historical status text as current instructions.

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
| AUD-006 | Plausible but unverified pixel-center discrepancy; current resize rule intentional | P3 | Establish calibration/raster convention before a versioned change | Independent landmarks through resize and full projection chain | Investigation pending; no geometry change authorized by this sequence | |
| AUD-011 | Intentional diagnostic metrics; official parity unverified | P1 before official benchmark claims; otherwise P3 | Keep diagnostic labels; separately validate official export/filtering/frames | Same-population official evaluator comparison | Parity pending; NDS/mAVE/mAAE unavailable | |
| AUD-012, including AUD-001 empirical impact | Confirmed evidence gap; attack sufficiency unverified | P1 before robustness/convergence claims | Bounded development confirmation with corrected gradients; freeze settings before regeneration | Paired histories/controls/seeds; objective trajectories; detection outcomes; evidence-driven schedule probes | Full-gradient PGD generation/replay complete and selected for sanitization; convergence remains unverified; patch/localization branch removed | |
| AUD-013 | Historical patch replay finding; affected branch removed by request | Retired | No implementation work remains in active scope | Classification PGD replay must remain unchanged during removal | Previous verification is historical; patch code and dedicated artifacts removed, no integration pending | |

## Active Evidence and Decisions

The detector is the frozen epoch-16 checkpoint; SHA256
`62771c91952ad4524107ab3e71d370b439202484152ac6dc5d11236a574fe4fb`.
Its weights, preprocessing, matching, label filtering and temporal contract stay
fixed. Full gradients retain current-frame decoder reference derivatives only;
clean forward values are unchanged and historical BEV remains detached.

The primary corpus is `pgd-full-gradient-evaluation-20261024`: CAM_FRONT
classification, epsilon 5/255, step 0.5/255, 80 iterations, one random start,
seed 42, FP32, isolated clean history. Generation and independent replay completed
for all 120 evaluation scenes / 4,814 frames. Final diagnostic mAP is 0.283382
clean, 0.281008 random noise and 0.083919 PGD. The historical detached corpus
reports 0.080531 PGD. Correct derivatives do not guarantee a lower mAP at a
fixed optimization budget; neither result establishes convergence.

Authoritative `metrics.json` and `replay_verification.json` are under
`outputs/adversarial/bevformer_r50_epoch16/pgd-full-gradient-evaluation-20261024/`.
The parent log plan and execution record retain source hashes and verification
provenance. Preserve shards referenced by canonical attack records.

## Scope Decision

The verified full-gradient classification PGD corpus is the sanitizer baseline.
Patch/localization code, configuration, tutorial cells and dedicated artifacts
are removed by user request; temporal patches are no longer planned. Phase 13
identity sanitization is next. Optional burst/continuous classification PGD
remains available. AUD-012 still limits worst-case/adaptive robustness claims.

Classification-PGD compatibility and mixed PGD provenance are preserved.
Historical audit/verification documents are unchanged;
references there to deleted patch payloads no longer support replay. Removing the
branch does not fix its historical projected-mask limitation or certify its results.
No patch source integration or commit remains pending.
