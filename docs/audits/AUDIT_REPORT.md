# Independent scientific audit — IPAAI

## Audit identity and scope

| Field | Value |
| --- | --- |
| Initial audit date | 2026-10-21 |
| Report persisted | 2026-10-22 |
| Audited branch | `debugging` |
| Audited base commit | `f1c8253fd4b6a62423f3914aa293bc313317717f` |
| Uncommitted changes included | **Yes**, including modified and untracked patch-evaluation/corpus files |
| Report-writing checkout | `debugging`, same HEAD; working tree clean before adding this report |
| Implementation collaboration target | Separate implementation agent on `main`; this report does not certify `main` |
| Audit mode | Read-only repository examination; user authorized temporary verification files under `/tmp` |
| Changes made by this reporting task | This report only; no production code, tests, instructions, commits, or merges |

This document preserves the completed audit, rather than rerunning it against the
current clean checkout. Line references describe the originally audited working
tree. The commit identifies its base, **not the entire audited snapshot**. The
original dirty diff was not archived by the auditor; some reviewed untracked
files may be absent from this checkout. Do not infer that a finding has been
fixed merely because a file or line differs on `main`.

The original Git status included these modified tracked paths:

```text
TASKS.md
configs/adversarial/patch.yaml
logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/console.log
logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/worker-cuda-1.log
logs/adversarial/bevformer_r50_epoch16/patch-strength-development-20261015/worker-cuda-2.log
notebooks/03_adversarial_attacks.ipynb
src/engine/__init__.py
src/engine/patch_evaluation.py
tests/test_adversarial.py
```

It also included these untracked paths/directories:

```text
logs/adversarial/bevformer_r50_epoch16/patch-localization-development-20261021/
scripts/evaluate_patch.py
src/engine/patch_corpus.py
```

No expensive training or GPU jobs were run. Existing work and experiment
artifacts were not modified. Instructions examined included [AGENTS.md](../../AGENTS.md)
and its required [TASKS.md](../../TASKS.md), with README, configurations, tests,
notebooks, and relevant handoff/provenance material supplying project context.

## Assessment and stable finding register

The repository is a credible BEVFormer-derived research implementation, but this
audit does not certify its robustness conclusions. Four implementation defects
and one attack-gradient limitation were confirmed. No Critical defect was
established. Passing tests support many invariants, not general mathematical
correctness or strong white-box attack optimization.

IDs are permanent references for implementation and review. AUD-001 through
AUD-005 correspond to findings C1 through C5 in the initial conversational
report. An implementation response should reference the relevant ID and provide
its commit, verification evidence, and residual limitations. A proposed change
is not an independently verified resolution. No remediation is recorded here.

| ID | Classification | Severity | Initial disposition | Subject |
| --- | --- | --- | --- | --- |
| AUD-001 | Confirmed scientific limitation | High | Open | Decoder stop-gradient truncates attack derivatives |
| AUD-002 | Confirmed bug, conditional | High | Open | Early stopping saves mixed-age training state |
| AUD-003 | Confirmed bug | Medium | Open | Unknown configuration keywords silently discarded |
| AUD-004 | Confirmed bug | Medium | Open | Subset checkpoint identity unsupported by inference loader |
| AUD-005 | Confirmed bug | Medium | Open | Generic distributed evaluation counts padding duplicates |
| AUD-006 | Suspected convention discrepancy | Low | Needs verification | Resize raster and calibration pixel-center conventions |
| AUD-007 | Intentional deviation / source conflict | N/A — informational | Recorded | Temporal sum in paper versus mean in reference code |
| AUD-008 | Intentional architecture/experiment deviations | N/A — informational | Recorded | Local baseline is not an exact paper reproduction |
| AUD-009 | Intentional versioned objective / specification conflict | N/A — informational | Recorded | Metric-center L1 versus older normalized-L1 wording |
| AUD-010 | Intentional attack-protocol deviations | N/A — informational | Recorded | Local objectives differ from the attack paper |
| AUD-011 | Intentional evaluation limitation | N/A — informational | Recorded | Prepared-box diagnostics are not official dataset scoring |
| AUD-012 | Unverified assumption / coverage gap | Not assigned | Unverified | Calibration does not establish attack convergence |
| AUD-013 | Unverified assumption / coverage gap | Not assigned | Unverified | Saved replay checks do not establish fresh corpus replay |

Severity totals for rated findings: **0 Critical, 2 High, 3 Medium, 1 Low**.
Five intentional-deviation records and two unverified-gap records are counted
separately; they are not seven additional confirmed bugs. The High total includes
AUD-001, whose derivative truncation is confirmed but whose attack-strength
impact remains unmeasured.

## A. Repository overview and audit plan

The principal execution path is:

```text
nuScenes keyframes and calibration
→ deterministic resize/normalization of six cameras
→ shared local ResNet → multiscale FPN
→ temporal attention → spatial attention → feed-forward block → BEV
→ deformable detection decoder
→ Hungarian assignment + focal/L1 losses
```

Frozen-model evaluation adds explicit temporal state, pixel PGD, object-centered
patch attacks, artifact replay, and pooled detection diagnostics. LiDAR paths and
calibration are auxiliary metadata, not detector inputs. SciPy supplies assignment;
the nuScenes devkit supplies metric algorithms; the main model is locally owned.
The inspected dependency environment used PyTorch `2.13.0+cu130`, with CUDA hidden
for audit verification. Requirements also pin torchvision and nuscenes-devkit.

The frozen experiment uses ResNet50, width 256, six BEV encoder and six decoder
layers, 300 queries, a 100×100 BEV, 450×800 images, and 700/150 official scenes.
Its saved contract records FP16, physical batch 1, accumulation 1, chronological
validation, and disabled callbacks. Source metadata identifies epoch 16,
optimizer step 224959, run `20260927-000625-032054`, and checkpoint SHA256
`62771c91952ad4524107ab3e71d370b439202484152ac6dc5d11236a574fe4fb`.
That hash was read from provenance; this audit did not run the numerical attack
checks on that checkpoint. The later project instructions explicitly distinguish
this completed experiment from the earlier R18 and 180/20 defaults.

The audit proceeded module by module:

1. Data, scene splits, targets, calibration, projection, and temporal geometry.
2. Backbone/FPN, deformable sampling, spatial/temporal attention, decoder, matching, and losses.
3. Training, accumulation, AMP policy, scheduler timing, resume, and evaluation.
4. Attack objectives, target selection, temporal state ownership, serialization, replay, and dirty patch-corpus changes.
5. Analytic probes and selected CPU tests; separate observed defects from adaptations and unverified claims.

## B. Source-to-code traceability

Source labels below resolve to authoritative publications or official code in the
source register. Upstream branch URLs are not immutable snapshots; the initial
audit did not pin every upstream source to a commit. Comparisons describe source
contents inspected during that audit, not a claim that the upstream repositories
were executed end to end.

| Mathematical requirement / algorithm | Local file and function | Evidence and conclusion |
| --- | --- | --- |
| Shared residual image backbone | `src/models/resnet.py:69`, `ResNet18`; `ResNet50` | Local implementation; independent torchvision-equivalence tests passed. R50 follows torchvision's variant. [S01], [S02]. |
| Top-down feature pyramid with lateral fusion | `src/models/fpn.py:48`, `FPN.forward` | C4/C5 fusion and added P6 form an intentional restricted pyramid. [S03]. |
| Camera projection: `p_camera = T_camera_from_ego p_ego`, pixel coordinates from `K p_camera` and depth division | `src/utils/geometry/frames.py:219`, `camera_from_reference_ego`; `projection.py:68`, `project_ego_points` | Transform direction, capture-time poses, depth masks, and FP32 arithmetic are supported by analytic/existing tests. Calibration convention remains AUD-006. |
| Multiscale deformable attention: weighted bilinear samples over heads, levels, and points | `src/models/deformable_attention.py:35`, `multi_scale_deformable_sample`; `MultiScaleDeformableAttention.forward` | Independent values/gradients and chunk-equivalence tests passed; offset units and normalization match the reference structure. [S04], [S05]. |
| BEVFormer spatial projection and camera aggregation, Eqs. 2–4 | `src/models/spatial_cross_attention.py:109`, `SpatialCrossAttention.forward` | Projected pillars, visibility masks, cyclic height sampling, and camera averaging. [S06], [S07]. |
| Temporal alignment and attention, Eq. 5 | `src/utils/geometry/bev.py:128`, `bev_warp_grid`; `src/models/temporal_self_attention.py:106`, `forward` | Backward warp maps current cells into previous coordinates; translation/yaw checks passed. Paper/code aggregation conflict: AUD-007. [S06], [S08]. |
| Encoder order and explicit temporal state | `src/models/bevformer.py`, `BEVEncoder.forward`, `BEVFormer.forward`; `src/engine/temporal.py` | Temporal attention, spatial attention, FFN with residual normalization; explicit history/candidate/commit behavior. [S06] and project temporal contract. |
| Iterative reference-center refinement | `src/models/detection_head.py:123`, `DetectionHead.forward` | Forward structure follows the reference; stop-gradient limitation: AUD-001. [S09]. |
| Focal classification and one-to-one assignment | `src/loss/hungarian_matcher.py:96`, `HungarianMatcher.forward`; `detection_loss.py:46`, `_layer_loss` | Stable focal arithmetic, positive-minus-negative matching cost, and independently matched auxiliary layers are consistent with the reference approach. [S10], [S11], [S12]. |
| Consistent box encoding/decoding and regression units | `src/utils/data/targets.py`, `prepare_detection_targets`, `decode_boxes`; `src/configs/loss_config.py` | Normalized XYZ at interfaces; metric center errors in assignment/loss; log dimensions and sine/cosine yaw. [S13]; AUD-009. |
| Annotated-keyframe history and scene isolation | `src/utils/data/nuscenes_dataset.py`, `NuScenesDataset`; `nuscenes_splits.py`, manifest builders/validation | Uses annotated sample chains, checks required keyframe files, filters zero combined sensor-point labels while retaining radar-only boxes. No split leakage was established by static review; full real-data integration was not rerun. |
| No-gradient history and successful-update training semantics | `src/engine/temporal.py:12`, `temporal_detection_forward`; `bevformer_trainer.py:361`, `_backward_batch`, `_update`, `_train_impl` | CPU tests support history isolation, partial accumulation normalization, scheduling, and ordinary resume. Early-stopping exception: AUD-002. |
| Score-ordered matching and pooled AP/TP errors | `src/utils/metrics.py:173`, `NuScenesDetectionMetrics.compute` | Uses official core algorithms; local input/filtering protocol is AUD-011. [S14], [S15]. |
| Projected gradient ascent with RGB/support constraints | `src/attacks/pgd.py:68`, `projected_gradient_ascent` | Image-only gradients, masked updates, projection to RGB/budget bounds, best evaluated candidate including clean/final iterate; tests passed. [S16], [S17]. |
| Object-centered patches, controls, and fixed localization associations | `src/attacks/patch.py`, `build_patch_controls`, `build_patch_objective`, `optimize_patch`; `patch_geometry.py`, `select_patch_masks`; `localization.py`, `FixedLocalizationObjective` | Independent view textures, clipped masks, deterministic clean target selection, equal-mask controls, target survival including replacement queries. [S16], [S18] and project adaptation; AUD-010. |
| Artifact provenance, resume, and pooled reporting | `src/engine/adversarial_corpus.py`; audited `patch_evaluation.py` and untracked `patch_corpus.py` | CPU replay/resume tests passed; saved-report verification versus independent fresh inference distinguished in AUD-013. |

## C. Findings

### AUD-001 — Decoder stop-gradient truncates attack derivatives

- **Classification / severity / status:** Confirmed scientific limitation; **High**; open. Not a claim that reference-style detector training is mathematically erroneous.
- **File/function:** `src/models/detection_head.py:123–141`, `DetectionHead.forward`; consumed by `src/attacks/pgd.py:164`, `projected_gradient_ascent`.
- **Source reference:** Official BEVFormer decoder [S09] also detaches refined reference points. PGD's gradient update is described by [S16], implemented in [S17], and required by the project white-box attack contract.
- **Expected behavior:** An attack using the derivative of the detector's forward mapping should include input-dependent reference centers used by later decoder layers, or explicitly describe the derivative as an approximation.
- **Actual behavior:** Each layer assigns `reference = center.detach()`. Subsequent forward outputs depend numerically on those centers, but autograd omits their contribution to the input derivative.
- **Confidence:** High for truncation; quantitative impact on frozen-checkpoint attack strength unmeasured.
- **Impact:** Incomplete gradients may weaken pixel/patch optimization and understate attack strength. Measured degradation from an existing saved attack remains evidence; this finding does not invalidate it or prove that a different gradient will always be stronger.
- **Recommended correction:** Evaluate an explicit attack-gradient path retaining reference-coordinate derivatives while preserving identical forward outputs and frozen weights. Preserve the existing training policy; do not silently redefine old experiments.
- **Proposed verification test:** Directional finite differences with nonzero regression weights, multiple decoder layers, dropout disabled, and points away from activation/sampling boundaries. Check forward equivalence between gradient policies, then compare attack strength on development observations.

Independent derivation: with `r1 = sigmoid(x)` and
`r2 = sigmoid(logit(r1) + x)`, the forward function is `sigmoid(2x)`.
Detaching `r1` removes half the derivative. At `x=0.3`, the full derivative is
approximately `0.4575684809`, while the detached derivative is `0.2287842405`.

The actual `DetectionHead` probe used seed 29, dimension 8, BEV 3×3, two queries,
two decoder layers, two attention heads, decoder FFN dimension 16, zero decoder
dropout, evaluation mode, and frozen parameters. Final regression-layer weights
were initialized from a normal distribution with standard deviation 0.25 to
exercise nonzero refinement derivatives. It differentiated the first query's
final normalized X center with respect to a random BEV input and used three
normalized random directions. Both finite-difference forwards used the same
gradient-enabled execution mode. These were synthetic weights, not the trained
checkpoint, and BEV-input checks, not a measured six-camera attack.

| Direction | Autograd | Central difference h=0.01 | h=0.003 | h=0.001 |
| --- | ---: | ---: | ---: | ---: |
| 0 | -0.0001604546705 | -0.0002115964890 | -0.0002135833056 | -0.0002086162422 |
| 1 | 0.0000029223665 | 0.0001758337021 | 0.0001688798220 | 0.0001490116119 |
| 2 | -0.0000505701064 | 0.0003069639206 | 0.0003079573216 | 0.0002682209015 |

Direction 2 has a sign reversal. Small-step finite differences show FP32
cancellation sensitivity, but the disagreement persists across step sizes.
Nonzero finite gradients alone do not establish the complete forward derivative.

### AUD-002 — Early stopping saves inconsistent model and optimizer ages

- **Classification / severity / status:** Confirmed bug, conditional on restoring best weights; **High**; open.
- **File/function:** `src/utils/callbacks.py:94–111`, `EarlyStopping.on_epoch_end`; `src/engine/bevformer_trainer.py:551`, `_validate`; lines 681–692, `_train_impl`; lines 761–775, `save_checkpoint`.
- **Source reference:** Project equivalent-resume contract in [AGENTS.md](../../AGENTS.md); PyTorch checkpoint guidance [S19] explains the need to preserve optimizer state for continuation.
- **Expected behavior:** A resumable checkpoint contains model, optimizer, scheduler, scaler, and counters from a coherent training point.
- **Actual behavior:** The validation callback restores older model weights; the trainer then saves them with current optimizer and other training state.
- **Evidence:** An actual AdamW/callback probe recorded best weight `-0.5367631912`, next-step weight `-0.6362264752`, and restored weight `-0.5367631912` while optimizer step remained `2`. Static control-flow inspection established checkpoint saving after restoration. This was not a full BEVFormer early-stopping/resume experiment.
- **Confidence:** High.
- **Impact:** Resume starts from mixed-age state rather than an equivalent continuation. The frozen baseline has callbacks disabled; no evidence establishes that its checkpoint was affected.
- **Recommended correction:** Save a coherent latest state before restoring best weights for returned inference use, or restore the corresponding complete training state. Define callback stop-state handling on resume explicitly.
- **Proposed verification test:** Trigger early stopping with AdamW, save/reload, then compare model parameters, optimizer moments, counters, scheduler/scaler state, and next update against a coherent reference continuation.

### AUD-003 — Unknown configuration keywords silently disappear

- **Classification / severity / status:** Confirmed bug; **Medium**; open.
- **File/function:** `src/utils/get_config.py:31–52`, `get_optim_from_config`; equivalent filtering in `get_loss_from_config`, `get_scheduler_from_config` (line 107), and `get_callbacks_from_config` (line 122).
- **Source reference:** Project configuration/reproducibility contract in [AGENTS.md](../../AGENTS.md); direct factory implementation and actual AdamW construction provide the evidence. No research-paper claim is needed for this API defect.
- **Expected behavior:** Unsupported experiment options fail clearly instead of silently selecting defaults.
- **Actual behavior:** Keywords absent from constructor signatures are discarded.
- **Evidence:** `{'lr': 0.0002, 'weight_decya': 0.2}` successfully constructed AdamW with actual `weight_decay=0.01`.
- **Confidence:** High. No such typo was established in the frozen baseline configuration.
- **Impact:** Recorded requested settings may not describe the executed experiment.
- **Recommended correction:** Reject unknown options and persist resolved optimizer parameter-group settings alongside requested settings. Handle legitimately supported constructor options explicitly.
- **Proposed verification test:** Misspelled optimizer/scheduler/callback options raise descriptive errors; valid settings survive construction and match resolved metadata.

### AUD-004 — Inference loader cannot read a subset dataset identity

- **Classification / severity / status:** Confirmed bug; **Medium**; open.
- **File/function:** `src/engine/bevformer_trainer.py:56–58`, `_dataset_identity`; `src/engine/evaluator.py:107`, `load_bevformer_inference`.
- **Source reference:** The trainer's serialized dataset contract and shared loader's full-checkpoint interface; project checkpoint/inference contract in [AGENTS.md](../../AGENTS.md).
- **Expected behavior:** Read supported trainer dataset identities, or reject unsupported evaluation populations explicitly.
- **Actual behavior:** A `Subset` is serialized as `{indices, dataset: {manifest, ...}}`, but inference accesses `val_dataset['manifest']` unconditionally.
- **Evidence:** A minimal checkpoint using the actual subset-identity serializer produced `KeyError: 'manifest'` before model/data construction. It was a schema-isolation probe, not a complete trained subset checkpoint round trip.
- **Confidence:** High.
- **Impact:** Subset diagnostic checkpoints cannot use the shared inference loader. The full baseline's direct dataset identity is unaffected.
- **Recommended correction:** Resolve nested identities while preserving the exact selected population. Explicitly validate any restrictions on chronological subsets; do not silently expand to the full manifest.
- **Proposed verification test:** Direct, subset, and nested-subset checkpoint loading; verify selected sample identities, order, gap handling, and informative rejection of unsupported forms.

### AUD-005 — Generic distributed evaluation overcounts padded observations

- **Classification / severity / status:** Confirmed bug; **Medium**; open.
- **File/function:** `src/engine/trainer.py:357–361`, `_build_sampler`; line 590, `_run_validation_loop`; line 1010 onward, `evaluate` reductions.
- **Source reference:** PyTorch 2.13 `DistributedSampler` [S20] explicitly pads when `drop_last=False`; generic evaluation should count each sample once.
- **Expected behavior:** Validation/test metrics use the intended dataset population exactly once.
- **Actual behavior:** Default distributed sampler padding adds observations that the generic reductions include without deduplication.
- **Evidence:** Actual samplers for three samples/two ranks produced `[0, 2]` and `[1, 0]`. Per-sample values `[1, 0, 0]` then average to `0.5` instead of `1/3`. This analytic sampler/reduction probe did not launch a distributed process group.
- **Confidence:** High.
- **Impact:** Generic evaluation metrics are biased for nondivisible populations. BEVFormer avoids this evaluation path through its overrides, including `BEVFormerTrainer._build_sampler` at line 259.
- **Recommended correction:** Use evaluation partitioning without duplicates with suitable synchronization, or one-rank evaluation. Simply dropping the tail would omit legitimate observations.
- **Proposed verification test:** Single-process versus two-rank validation/test equality on a nondivisible dataset with deliberately unequal sample losses, including prediction-population equality.

### AUD-006 — Raster and calibration pixel-center conventions need validation

- **Classification / severity / status:** Suspected convention discrepancy; **Low**; needs verification, not an undisclosed implementation bug.
- **File/function:** `src/utils/data/transforms.py:38–41`, `resize_intrinsics`; lines 63–65 and 145–152, `ImagePreprocessor.resize_rgb`; `src/utils/geometry/projection.py`, `project_ego_points`.
- **Source reference:** Project image/calibration contract explicitly requires direct intrinsic scaling; interpolation convention is documented by PyTorch [S21] and the local preprocessor.
- **Expected behavior:** Pixel landmarks and projected coordinates agree under a declared common coordinate convention.
- **Actual behavior:** Intrinsics map `u` to `s*u`, while `align_corners=False` raster interpolation maps integer pixel-center coordinates to `s*(u+0.5)-0.5`.
- **Evidence:** At scale 0.5, coordinate 100 maps to 50 by intrinsic scaling versus 49.75 by the integer-center raster mapping: a 0.25 output-pixel difference. This is an analytic convention check, not a measured calibration error on nuScenes.
- **Confidence:** High in the conditional coordinate derivation; practical impact and the intended dataset convention remain unverified.
- **Impact:** Potential small systematic projection offset. Existing scaling tests alone do not establish raster/landmark alignment.
- **Recommended correction:** Establish the convention experimentally before changing code or the specification. The current implementation explicitly follows the requested scaling rule; a change needs a versioned experimental interpretation.
- **Proposed verification test:** Resize coordinate ramps or synthetic landmarks, independently project known points through the full calibration chain, and compare locations across image sizes and pixel-center conventions.

### AUD-007 — Paper temporal sum versus reference-code mean

- **Classification / severity / status:** Intentional deviation with an authoritative-source conflict; **N/A — informational**; recorded.
- **File/function:** `src/models/temporal_self_attention.py`, `TemporalSelfAttention.forward` and its attention configuration; `src/models/deformable_attention.py`, temporal source normalization/aggregation.
- **Source reference:** BEVFormer Eq. 5 [S06] uses a sum; official temporal attention [S08] uses a mean across the two sources.
- **Expected behavior:** Identify the selected interpretation explicitly; do not claim exact agreement with both sources.
- **Actual behavior:** IPAAI independently normalizes the historical/current contributions and uses a fixed mean, following reference code.
- **Evidence:** Source comparison and passing `test_temporal_source_softmax_is_independent_and_mean_is_fixed`.
- **Confidence:** High for the inspected sources.
- **Impact:** A factor-of-two aggregation distinction matters within residual blocks; it is not automatically a local bug.
- **Recommended correction:** Preserve the declared variant and document the conflict. Changing it is an ablation, not a silent repair.
- **Proposed verification test:** An identity-value two-source oracle checks separate softmax and the exact factor 1/2; retain the existing test and compare any alternative as a separate configuration.

### AUD-008 — The local architecture and completed experiment are adaptations

- **Classification / severity / status:** Intentional architecture/experiment deviations; **N/A — informational**; recorded.
- **File/function:** `src/configs/model_config.py`, `ModelConfig`; `src/models/resnet.py`, `fpn.py`, `bevformer.py`, `detection_head.py`; `src/utils/geometry/projection.py:51–58`, `bev_reference_points`; `configs/train_BEVFormer.yaml`.
- **Source reference:** [S01]–[S09], project current/completed-experiment contracts, README, and frozen checkpoint provenance.
- **Expected behavior:** Name and record architecture, initialization, sampling, and dataset choices as a BEVFormer-derived baseline.
- **Actual behavior:** Restricted FPN levels, BEV size, query count, summed row/column positional encoding, pillar heights, and omitted velocity differ from the published full system. Default local pillar heights over `[-5, 3]` are `[-4, -2, 0, 2]`; inspected reference construction uses approximately `[-4.5, -2.1667, 0.1667, 2.5]` ([S22]). The completed R50 six-layer 700/150 run differs from older R18 and three-encoder-layer 180/20 plans.
- **Evidence:** Configuration/source inspection; torchvision-equivalence and model shape/gradient tests passed. Later AGENTS instructions explicitly state the completed 700/150 experiment supersedes the older split for this checkpoint.
- **Confidence:** High for observed differences; no equivalence in accuracy or memory is established.
- **Impact:** Paper leaderboard performance, memory estimates, and robustness cannot be assumed for this configuration.
- **Recommended correction:** Keep variants/configurations explicit and preserve checkpoint contracts; do not modify the frozen architecture merely to imitate the paper.
- **Proposed verification test:** Assert saved/loaded architecture, pillar positions, FPN levels, pretrained identifier/hash, and scene manifest; evaluate architectural changes as fresh runs.

### AUD-009 — Versioned metric-center regression conflicts with older wording

- **Classification / severity / status:** Intentional objective with a specification conflict; **N/A — informational**; recorded.
- **File/function:** `src/configs/loss_config.py`, `LossConfig`; `src/loss/hungarian_matcher.py:13`, `_center_scale`, and `forward`; `src/loss/detection_loss.py:46`, `_layer_loss`; `src/utils/data/targets.py`.
- **Source reference:** Older Matching and Loss Contract in [AGENTS.md](../../AGENTS.md) says normalized-parameter L1; `metric_centers_v2` and handoff documentation specify metric center differences. Official BEVFormer box utilities [S13] retain metric centers despite the normalization function's name.
- **Expected behavior:** Matching, regression, encoding, and metadata use a consistent, explicit unit convention.
- **Actual behavior:** Outputs/targets contain normalized XYZ; matcher and loss multiply differences by configured range extents to recover meters. Dimensions remain logarithmic; yaw uses sine/cosine. Legacy objective configurations are rejected.
- **Evidence:** Direct formula/source inspection and passing loss tests; the deliberate conversion is versioned, rather than silently mixed between matcher and loss.
- **Confidence:** High.
- **Impact:** Nominal L1 weights have different meaning from normalized-center L1. Older instruction wording can mislead future implementations or comparisons.
- **Recommended correction:** Reconcile documentation in an authorized future task; preserve objective versioning and never reinterpret old checkpoints silently.
- **Proposed verification test:** Fixed metric errors under different normalization extents produce the same center matching/loss contributions; old objective versions fail resume compatibility checks.

### AUD-010 — Attack objectives and protocols differ from the research paper

- **Classification / severity / status:** Intentional project adaptations; **N/A — informational**; recorded.
- **File/function:** `src/attacks/objectives.py`, `FinalClassificationObjective`; `localization.py`, `FixedLocalizationObjective`; `patch.py`, objective/optimization helpers; `src/engine/temporal.py`, candidate/commit state.
- **Source reference:** Xie et al., Sections 4–5 [S16], official PGD/patch implementations [S17], [S18], and project adversarial contract.
- **Expected behavior:** State the local objective, association, camera, support, and history policies; do not transfer paper conclusions automatically.
- **Actual behavior:** Final-decoder sigmoid focal classification with Hungarian assignment; separate mean planar Euclidean center error and wrap-safe cosine orientation error; no velocity. Localization fixes clean associations, handles barrier symmetry, and reports final target survival using all decoded queries. Isolated, burst, and continuous histories are separate protocols.
- **Evidence:** Source/formula inspection and passing attack-objective, masking, state, and survival tests. The paper's classification and combined localization objectives are not the same as these local choices.
- **Confidence:** High for the distinction; attack effectiveness on the frozen model remains a separate empirical question.
- **Impact:** This is an annotation-assisted digital experiment, not an exact paper reproduction or demonstrated physical patch attack. Independently optimized camera textures do not establish physical consistency.
- **Recommended correction:** Keep distinct experiment labels, frozen weights, clean target selection, and equal-mask controls. Changes to objectives or populations require new results.
- **Proposed verification test:** Independent objective values/gradients, angle-wrap/barrier symmetry, fixed associations, replacement-query survival, exact support/RGB bounds, and independent temporal state across comparison arms.

### AUD-011 — Prepared-box diagnostics are not full official nuScenes scoring

- **Classification / severity / status:** Intentional evaluation limitation; **N/A — informational**; recorded.
- **File/function:** `src/utils/metrics.py:19–41`, `NuScenesDetectionMetrics`; `_convert` at line 60 and `compute` at line 173; `evaluate_nuscenes_detection`; target preparation/dataset filtering upstream.
- **Source reference:** Official nuScenes algorithms [S14] and dataset filtering [S15].
- **Expected behavior:** Label local diagnostics accurately; official benchmark claims require the full export/frame/filtering/evaluation protocol.
- **Actual behavior:** Local prepared ego-frame boxes use official matching/AP/TP routines and class range filtering, pooled across samples. Full dataset filtering, including bicycle-rack handling, is not established by this path. Velocity and attributes are omitted by the baseline, and NDS is correctly unavailable. Saved score thresholds and target preparation also define the diagnostic population.
- **Evidence:** Metric/source inspection and known-solution metric tests passed. The result explicitly declares `prepared_ego_boxes_with_class_range_filter`.
- **Confidence:** High for the protocol distinction; numerical difference from complete official evaluation was not measured.
- **Impact:** Local mAP/TP errors should not be presented as official full-validation NDS or assumed exactly equivalent to official dataset scoring. Ego-plane approximations and filtering deserve parity checks.
- **Recommended correction:** Retain truthful protocol labels and missing components; use the full official evaluator for benchmark-quality claims without fabricating velocity/attributes.
- **Proposed verification test:** Export a fixed prediction population in the correct global convention; compare against official filtering/evaluation on the same samples, including bicycle racks, class-range boundaries, score selection, and nonzero ego pitch/roll.

### AUD-012 — Calibration is not evidence of attack convergence

- **Classification / severity / status:** Unverified assumption / coverage gap; **severity not assigned**; unverified, not a newly confirmed defect.
- **File/function:** `src/engine/patch_calibration.py:394–405`, `_finish_patch_calibration`; `src/engine/patch_evaluation.py`, `summarize_patch_calibrations`; `src/attacks/pgd.py`, best-candidate selection.
- **Source reference:** Project requirement to establish attack strength before interpreting weak degradation; attack objectives/protocols in [S16], [S17]. The monotonicity observation follows directly from best-so-far selection.
- **Expected behavior:** Distinguish improvement over controls, adequacy of a selected schedule, and actual optimization convergence.
- **Actual behavior:** The rule compares 40/80-step mean objective gains and requires positive margins over random/gray controls. Nondecreasing best-so-far gains are largely expected when deterministic trajectories are nested. The generated report already states that surrogate gains do not establish convergence.
- **Evidence:** Static decision-rule inspection; no frozen-model convergence experiment was run by the auditor.
- **Confidence:** High that the rule does not prove convergence; sufficiency of the chosen attack remains unknown.
- **Impact:** Small degradation cannot alone establish robustness; gains in a surrogate do not imply every detection worsens.
- **Recommended correction:** Keep the existing caveat and obtain broader development evidence, especially after resolving AUD-001. Do not relabel historical results.
- **Proposed verification test:** Compare step sizes, longer runs, independent restarts, gradient policies, and a gradient-independent check on a predetermined development population. Report objective trajectories, target disappearance, survivor errors, and pooled metrics separately.

### AUD-013 — Saved replay flags do not establish fresh corpus inference

- **Classification / severity / status:** Unverified assumption / coverage gap; **severity not assigned**; unverified, not a claim that saved artifacts are corrupt.
- **File/function:** Originally untracked `src/engine/patch_corpus.py:245–306`, `_verify_scene_report`; `_completed_scene`, `_finish_corpus`; corresponding patch generation/replay in `patch_evaluation.py`.
- **Source reference:** Project reproducible artifact/replay contract; audited verification function. This file belonged to the dirty snapshot and may be absent from the base commit.
- **Expected behavior:** Distinguish artifact integrity, generation-time replay, aggregate recomputation, and independent fresh detector inference.
- **Actual behavior:** The corpus verifier checks hashes, provenance, saved RGB/prediction replay flags, support flags, and recomputed aggregates. It does not itself rerun detector inference over the completed corpus.
- **Evidence:** Function inspection and passing synthetic corpus/replay tests. During the original audit, active corpus-plan code hashes matched inspected files; no full real-corpus model replay was performed by the auditor. Existing generation-time replay evidence was not dismissed.
- **Confidence:** High about verifier scope; full real-corpus fresh replay remains unverified.
- **Impact:** Integrity checks support reuse but cannot substitute for independent inference when making that stronger claim.
- **Recommended correction:** Label verification scope explicitly and perform separate fresh replay before claiming it. Preserve original artifacts/provenance.
- **Proposed verification test:** In a fresh process, reconstruct chronological clean history, reload frozen weights and saved masks/textures, reproduce RGB and predictions, and recompute pooled metrics. Include scene/gap resets, ineligible frames, and interrupted/resumed scenes.

## D. Verification performed and remaining coverage

### Executed evidence

The original audit ran **293 distinct passing tests**, with **8 CUDA cases
skipped**. In the second test batch, **14 CLI/DDP/download cases were
deselected**. Real-data integration tests were not run. These are historical
results for the dirty audit snapshot, not test results for today's clean tree
or for `main`.

| Batch | Selection | Result |
| --- | --- | --- |
| First | `test_geometry.py`, `test_model.py`, `test_loss.py`, `test_metrics.py`, `test_adversarial.py` | 162 passed, 3 CUDA skipped; one additional test blocked by the auditor's temporary-file guard |
| Second | `test_datasets.py`, `test_trainer.py`, `test_visualization.py`, and the blocked adversarial resume test; selection `not cli and not ddp and not download` | 131 passed, 5 CUDA skipped, 14 deselected |

The initial blocked test was
`test_corpus_resume_regenerates_only_interrupted_scene`. The audit guard
misresolved `os.unlink(..., dir_fd=...)` during legitimate `/tmp` cleanup. After
correcting the guard to resolve directory-relative paths, the test passed.
No unresolved repository test failure remained among the selected tests.

Verification used CPU-only execution (`CUDA_VISIBLE_DEVICES=''`), disabled bytecode
writes and pytest's repository cache, redirected Matplotlib/cache/test artifacts
under `/tmp`, and restricted verification writes to temporary locations. The
second batch and final probes recorded no out-of-`/tmp` write attempts. Earlier
import attempts were blocked before tests ran because library/plotting setup
wanted temporary files; these were audit-environment failures, not repository
defects. Temporary files were allowed only after the user's approval.

Independent analytic probes additionally established:

- Bilinear sampling of values `[1, 2; 3, 4]` at normalized center `(0.5, 0.5)` gives `2.5`, value gradients `[0.25, 0.25, 0.25, 0.25]`, and normalized-location gradient `[2, 4]`.
- Translation `(3, 4, 5)` maps point `(1, 2, 3)` to `(4, 6, 8)`; applying the inverse recovers the input.
- The actual decoder, callback/AdamW, optimizer factory, subset schema, and sampler probes produced the evidence recorded under AUD-001 through AUD-005.
- Static parsing covered 92 Python files (72 source, 10 test, 10 script files); three notebooks were read as JSON but not executed.

Temporary evidence files from the original audit were still present and read
when this report was persisted:

```text
/tmp/ipaai_audit_runner.py
/tmp/ipaai_audit_probes.py
/tmp/ipaai-audit-probes.json
```

These paths are ephemeral, not version-controlled evidence archives. The
substantive measured results and probe conditions are embedded above so that the
report does not rely solely on their survival. The original dirty diff and full
raw test output were not captured as immutable report attachments. No tests were
rerun merely to transfer this report.

### Coverage assessment

Existing tests provide substantial evidence: independent bilinear oracles,
torchvision backbone equivalence, geometry transform chains, scene/history
resets, loss edge cases, metric known solutions, partial accumulation,
dropout-resume equivalence, and attack support/replay behavior. The audit did
not infer correctness solely from those passes.

Important gaps remain:

1. Full detector input-derivative checks with trained/nonzero refinement branches (AUD-001).
2. Early-stopping checkpoint coherence, including optimizer moments and next update (AUD-002).
3. Subset/nested-subset inference reconstruction (AUD-004).
4. Rejection of unknown nested configuration options (AUD-003).
5. Generic distributed evaluation on nondivisible datasets (AUD-005).
6. End-to-end raster/calibration landmark alignment (AUD-006).
7. Full official nuScenes export/filtering/metric parity (AUD-011).
8. Frozen-checkpoint attack-strength comparisons and independent completed-corpus inference replay (AUD-001, AUD-012, AUD-013).
9. Current-environment GPU AMP, multi-process DDP, CLI, and real-data integration verification. Existing tests for some of these are present but were not executed in this audit.

The 120-scene adversarial evaluation partition is held out from sanitizer
development, not an untouched detector test set: the 150 official validation
scenes had already monitored detector training, as acknowledged by AGENTS.md.

## E. Prioritized remediation and collaboration follow-up

These are recommendations for separately authorized work, not fixes performed
or approvals to launch experiments.

1. **AUD-001:** Establish an output-equivalent complete input-gradient path and measure its development-set attack strength before interpreting weak localization degradation as robustness.
2. **AUD-002:** Repair coherent latest-checkpoint saving before enabling restoring early stopping for resumable runs.
3. **AUD-003:** Reject unknown settings and record effective optimizer configuration.
4. **AUD-004 and AUD-005:** Handle subset inference identities and eliminate generic distributed evaluation duplication.
5. **AUD-006 through AUD-011:** Validate the pixel-center convention and reconcile/document deliberate source/specification differences without silently changing the frozen experiment.
6. **AUD-012 and AUD-013:** Complete development attack-strength validation and fresh artifact replay; then official evaluator parity and targeted GPU/AMP/DDP checks as resources and authorization permit.

Unresolved uncertainties include the frozen checkpoint's sensitivity to omitted
gradient paths, real attack convergence, pixel-center calibration impact,
official metric parity, independent full-corpus replay, GPU/distributed behavior,
and exact reconstruction of the original uncommitted audit snapshot. The
implementation agent's `main` changes require a new explicitly scoped review.

For later review, retain each ID and its original evidence; distinguish a proposed
correction, an implemented correction, and independent verification. Record the
implementation commit and tests with any future disposition. Do not close
informational deviations by changing architecture or historical reports merely
to resemble a reference implementation.

## Source register

The external references below were inspected during the original audit. This
report-writing task preserves those references without making new web-verification
claims. Project-internal contracts and source code are authoritative for API and
reproducibility findings that have no research-paper equivalent.

- **S01:** He et al., *Deep Residual Learning for Image Recognition*. https://arxiv.org/abs/1512.03385
- **S02:** Official torchvision ResNet implementation. https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
- **S03:** Lin et al., *Feature Pyramid Networks for Object Detection*. https://arxiv.org/abs/1612.03144
- **S04:** Zhu et al., *Deformable DETR: Deformable Transformers for End-to-End Object Detection*. https://arxiv.org/html/2010.04159v4
- **S05:** Official Deformable DETR multiscale deformable attention. https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/ops/modules/ms_deform_attn.py
- **S06:** Li et al., *BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers*, Eqs. 2–5 and implementation sections. https://arxiv.org/html/2203.17270v2
- **S07:** Official BEVFormer spatial cross-attention. https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py
- **S08:** Official BEVFormer temporal self-attention. https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/temporal_self_attention.py
- **S09:** Official BEVFormer iterative decoder, including detached reference refinement. https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/decoder.py
- **S10:** Lin et al., *Focal Loss for Dense Object Detection*. https://arxiv.org/abs/1708.02002
- **S11:** Official torchvision sigmoid focal-loss implementation. https://github.com/pytorch/vision/blob/main/torchvision/ops/focal_loss.py
- **S12:** Official Deformable DETR Hungarian matcher. https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/matcher.py
- **S13:** Official BEVFormer box encoding/decoding utilities. https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/core/bbox/util.py
- **S14:** Official nuScenes detection matching/AP/TP algorithms. https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/algo.py
- **S15:** Official nuScenes dataset loading/filtering, including bicycle racks. https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/common/loaders.py
- **S16:** Xie et al., *On the Adversarial Robustness of Camera-based 3D Object Detection*, Sections 4–5. https://arxiv.org/html/2301.10766v2 (project-linked PDF: https://arxiv.org/pdf/2301.10766)
- **S17:** Authors' BEV-Attack PGD implementation. https://github.com/Daniel-xsy/BEV-Attack/blob/master/mmdet_adv/projects/mmdet3d_plugin/attacks/attacker/pgd.py
- **S18:** Authors' BEV-Attack patch implementation. https://github.com/Daniel-xsy/BEV-Attack/blob/master/mmdet_adv/projects/mmdet3d_plugin/attacks/attacker/patch_attack.py
- **S19:** PyTorch, saving/loading a general checkpoint for inference or resuming training. https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html#saving-loading-a-general-checkpoint-for-inference-and-or-resuming-training
- **S20:** PyTorch 2.13 distributed sampler implementation and padding contract. https://github.com/pytorch/pytorch/blob/v2.13.0/torch/utils/data/distributed.py
- **S21:** PyTorch interpolation documentation. https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.interpolate.html (documentation version differs from the audited installed 2.13 build; no installed-version parity claim is implied).
- **S22:** Official BEVFormer encoder reference-height construction. https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/encoder.py

[S01]: https://arxiv.org/abs/1512.03385
[S02]: https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
[S03]: https://arxiv.org/abs/1612.03144
[S04]: https://arxiv.org/html/2010.04159v4
[S05]: https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/ops/modules/ms_deform_attn.py
[S06]: https://arxiv.org/html/2203.17270v2
[S07]: https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/spatial_cross_attention.py
[S08]: https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/temporal_self_attention.py
[S09]: https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/decoder.py
[S10]: https://arxiv.org/abs/1708.02002
[S11]: https://github.com/pytorch/vision/blob/main/torchvision/ops/focal_loss.py
[S12]: https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/matcher.py
[S13]: https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/core/bbox/util.py
[S14]: https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/algo.py
[S15]: https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/common/loaders.py
[S16]: https://arxiv.org/html/2301.10766v2
[S17]: https://github.com/Daniel-xsy/BEV-Attack/blob/master/mmdet_adv/projects/mmdet3d_plugin/attacks/attacker/pgd.py
[S18]: https://github.com/Daniel-xsy/BEV-Attack/blob/master/mmdet_adv/projects/mmdet3d_plugin/attacks/attacker/patch_attack.py
[S19]: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html#saving-loading-a-general-checkpoint-for-inference-and-or-resuming-training
[S20]: https://github.com/pytorch/pytorch/blob/v2.13.0/torch/utils/data/distributed.py
[S21]: https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.interpolate.html
[S22]: https://github.com/fundamentalvision/BEVFormer/blob/master/projects/mmdet3d_plugin/bevformer/modules/encoder.py
