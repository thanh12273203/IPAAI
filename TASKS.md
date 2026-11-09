# TASKS.md — Active Work

Read this file and `AGENTS.md` each session. Keep current actions and decisions
here; detailed measurements belong in experiment artifacts. Audit dispositions
remain in [REMEDIATION.md](docs/audits/REMEDIATION.md). Historical reports and
source snapshots must not be rewritten to match newer code.

## Current Position — Phase 13, Step 3d

The epoch-16 BEVFormer detector is frozen. Full-gradient isolated and continuous
PGD corpora, independent replay, and the identity-processor check are complete.
Gaussian FlowPure model/training Steps 3a/3b are committed at `e2fb40e`; the
10-epoch purifier is trained. Step 3c six-camera integration is implemented;
Step 3d's first three development evaluations are complete.

The remaining obstacle is benign detection cost, not missing training or replay
infrastructure. On the same 81 development frames, averaged over seeds 42/43/44:

| Arm | Diagnostic mAP |
| --- | --- |
| Clean | 0.340735 |
| Random-noise control | 0.322943 |
| Saved continuous PGD | 0.170682 |
| FlowPure + clean | 0.262824 |
| FlowPure + PGD | 0.259981 |

The purifier recovers **52.5% of the mAP lost to PGD**, but costs **22.9% of clean
mAP**. Similar purified-clean and purified-PGD scores do not themselves indicate
failure; their substantial deficit to original clean performance is unresolved.
Gaussian reconstruction MSE improves from about 0.02250 to 0.000434, which does
not establish detection preservation. These are three stochastic replicates of
two scenes, not 243 independent frames. Full-corpus purification evaluation
remains on hold; small-object/video inspection is still pending.

## Next Actions — Development Acceptance, Then Evaluation

1. [ ] **Inspect the completed pilot.** Review chronological videos and small-object
   detail, especially bicycle and motorcycle detections. Check per-class AP,
   localization errors, clipping and reconstruction alongside aggregate mAP.
   Motorcycle AP after purification is below even the unpurified PGD result on
   this subset; do not infer dataset-wide behavior from two scenes.
2. [ ] **Run a bounded lower-noise diagnostic with the existing checkpoint.**
   Compare inference `sigma=0.05` and `0.10` against the completed `0.15` baseline,
   keeping ten Euler intervals, all six cameras, seeds 42/43/44 and the identical
   81-frame continuous corpus. Use `t_start = 1 - sigma / 0.3` and the corresponding
   interval width. Training already covers these times; no retraining or PGD
   regeneration is required. Keep the default YAML and previous reports intact;
   record each diagnostic configuration under a distinct run name. This replaces
   the earlier no-noise-ablation plan with two targeted development settings,
   not a broad sweep. `sigma=0` is an identity control only.
3. [ ] **Select or reject using an explicit benign-cost criterion.** Proposed gate:
   maximize mean sanitized-PGD mAP subject to at most **5% relative clean-mAP
   loss**; confirm the criterion before selection, without using evaluation data.
   Report every seed and mean/spread, not the best draw. If both candidates fail,
   report that outcome. If needed, first separate current-image damage from
   accumulated memory damage using a clean-only fixed-clean-history versus
   processed-history comparison. A fixed-noise 10-versus-20-interval check is a
   conditional solver diagnostic, not an automatic sweep. Do not silently expand
   into another training study.
4. [ ] **Confirm on the broader 30-scene development partition.** Obtain matched
   continuous clean/PGD coverage for any additional scenes; the existing pilot
   contains only two scenes. Freeze the accepted purifier settings and protocol
   before the 120-scene evaluation. Estimate and review generation/evaluation
   cost before launching broader runs.
5. [ ] **Evaluate accepted settings on retained full corpora.** Reuse saved attacks
   and the same frozen detector, with clean/noise/PGD/sanitized-clean/sanitized-PGD
   arms. Preserve isolated and continuous protocols as separate reports. Use
   three full-trajectory stochastic replicates with paired camera noise; never
   pool their detections. Report benign cost, recovery, per-class AP, localization,
   latency, memory and clipping, with a small number of comparison videos.
6. [ ] **Step 3e — Adaptive white-box evaluation.** After non-adaptive acceptance,
   integrate PGD/EOT through the actual purifier, final clamp, normalization and
   full detector decoder gradients. Freeze both models and optimize RGB only;
   keep preceding BEV fixed during trials and commit only the selected processed
   observation. Verify fixed-noise gradients against finite differences and test
   attacks with fresh purification draws. Check EOT and attack-budget sufficiency
   before robustness claims. The current replay adapter uses no gradients and
   is not the adaptive attack path; do not substitute identity/BPDA gradients or
   fewer solver steps silently.

## Fixed Experimental Contracts

- Keep detector weights, direct-scaling geometry, preprocessing, labels, matching
  and decoding fixed. Detector identity is recorded in
  `logs/adversarial/bevformer_r50_epoch16/frozen/source.json`.
- Preserve `configs/adversarial/scenes.json`: 700 training / 30 development /
  120 evaluation scenes. The detector previously monitored all 150 validation
  scenes; the evaluation partition is held out from sanitizer selection, not an
  untouched detector test set. Tune only on development data.
- Retained PGD recipe: CAM_FRONT classification, RGB `[0,1]` at 450x800,
  epsilon 5/255, step 0.5/255, 80 updates, one random start, seed 42, FP32 and
  full current-frame decoder gradients. Historical BEV is detached. Isolated
  attacks use clean prehistory; continuous attacks commit each arm's own input
  with zero warmup. Neither performs joint sequence backpropagation.
- Gaussian training: `x0 = x1 + 0.3*z`, `xt = (1-t)*x0 + t*x1`,
  `t ~ Uniform(0,1)`, target velocity `x1-x0`, MSE, paired clean/noisy images.
  `sigma_max=0.3` is standard deviation, not variance; extra CFM path noise is
  zero. No transport rematching, PGD training pairs or `[-1,1]` conversion.
- Inference starts at `y + sigma*z`, at `1-sigma/sigma_max`, and integrates to 1
  using successive Euler time-grid differences. Do not clip noisy endpoints or
  intermediate states. Clamp only final RGB and report clipping. Injected Gaussian
  sigma is not a bound or guarantee for adversarial perturbations.
- Use one shared image-only U-Net for all six cameras, without oracle camera
  selection, labels or clean references at inference. Noise is local and keyed by
  sample/camera/replicate, stable across micro-batching and paired across sanitized
  arms. Each continuous arm owns its processed history; isolated evaluation keeps
  its declared clean prehistory. Reset state at scenes/gaps. Preserve the frozen
  detector's backend policy and the purifier's FP32/TF32-off policy separately.
- The local width-64, `[1,2,2,4]`, two-block U-Net and 26,380-update training
  horizon are resource adaptations, not upstream DDPM++/300k-update reproduction.
  Reference: [FlowPure paper](https://arxiv.org/pdf/2505.13280v1), Gaussian trainer
  and sampler at [upstream revision d55cb44](https://github.com/DistriNet/FlowPure/tree/d55cb44ca786b2ac05f9c83177cefb0b456c017b).
  Preserve the implemented `x1-x0` derivative and exact integration endpoint.

## Completed Evidence and Artifact Locations

### Retained PGD and identity replay

PGD run roots are `{data,logs,outputs}/adversarial/bevformer_r50_epoch16/<run>/`.
Keep perturbation archives and worker shards referenced by canonical records,
source/configuration snapshots, and `metrics.json` / `replay_verification.json`.

| Run | Verified coverage and purpose |
| --- | --- |
| `pgd-full-gradient-evaluation-20261024` | Isolated: 120 scenes / 4,814 frames; 27.05 GiB corpus; clean/PGD mAP 0.283382 / 0.083919 |
| `pgd-continuous-evaluation-20261103-213437` | Continuous: 120 scenes / 4,814 frames; clean/PGD mAP 0.283382 / 0.098364; generation and replay took 90.9 h |
| `pgd-continuous-development-20261103-191814` | Development fixture: scene-0559 and scene-0971, 81 frames; generation and replay complete |
| `identity-full-replay-20261030-210741` | All 4,814 isolated frames; exact identity/reference metrics; report in the output run's `identity_verification.json` |

The continuous run's launch hash predates an intentional, AST-equivalent wrapping
change in `observation_processing.py`. Strict source-hash replay/resume requires
the recorded source version; never rewrite launch hashes. Later evaluations record
their own provenance and reference compatibility. Historical detached-gradient
results remain separately labeled; they do not replace the corrected corpora.

### FlowPure training and development

- Training code/configuration is in main. **Keep `.worktrees/flowpure-step1`**:
  it still holds training artifacts. Run `pid161780_20261105-151516` completed
  ten epochs / 26,380 updates in 33.9 h, using Adam 2e-4, global batch 64 and
  all 168,780 training camera images. Epoch 10 is best, development CFM 0.00321337.
- Best checkpoint:
  `.worktrees/flowpure-step1/logs/sanitization/flowpure/FlowVelocityUNet/best/pid161780_20261105-151516.pt`.
  Sibling `checkpoints/<run>.pt` retains resumable state; `<run>/` holds training
  configuration/source metadata required to load and reproduce the experiment.
- Development prefix: `flowpure-development-20261108-031136`; runs end in
  `-seed42`, `-seed43`, `-seed44`. Each completed in 11.7–12.2 minutes with exact
  reference metric agreement. Logs/config/status are under
  `logs/sanitization/flowpure/<run>/`; reports under
  `outputs/sanitization/flowpure/<run>/`. Seed 42 includes clean/PGD six-camera
  comparison videos. Summary:
  `outputs/sanitization/flowpure/flowpure-development-20261108-031136-summary.json`.
- Implemented evaluator: `src/engine/flowpure_evaluation.py`, processor in
  `src/engine/observation_processing.py`, CLI `scripts/evaluate_robustness.py`.
  Last recorded verification: 72 FlowPure/adversarial and six visualization tests
  passed; training integration previously passed 24 focused checks. These verify
  implementation behavior, not adaptive robustness or development acceptance.

## Retired Directions and Scientific Limits

- **Cancelled:** patch/localization attacks, including temporal patches; code and
  dedicated artifacts were removed. Do not revive their old tasks or commands.
- **Superseded:** deterministic PGD/CW-pair FlowPure training and the generic
  noise-to-image `flowpure_stoch.py` route. Gaussian-paired training is the chosen
  sanitizer. Remove these alternatives from the implementation backlog.
- **Not scheduled:** burst PGD, extra temporal/camera/native-resolution sweeps,
  joint sequence attacks, broad noise/architecture searches, library migration
  to `flow_matching`, and speculative larger-network or detector-aware retraining.
  Existing supported protocols/configs stay available; this is plan retirement,
  not authorization to delete compatible code or retained corpora. Reopening one
  of these studies requires a new explicit decision after the bounded diagnostics.
- **AUD-006 declined:** retain frozen geometry. No detector retraining or corpus
  regeneration follows from retiring that experiment. AUD-001–005 and RGB-range
  corrections are verified; preserve their numerical behavior.
- **AUD-011:** local diagnostic metrics do not establish official nuScenes parity;
  NDS/mAVE/mAAE remain unavailable. Official parity is not a gate for these paired
  local comparisons, but is required before official benchmark claims.
- **AUD-012:** finite-budget PGD does not certify convergence or worst-case
  robustness. Saved bare-detector attacks measure non-adaptive recovery only.
  Adaptive/EOT evaluation remains active; Gaussian training alone establishes
  neither cross-attack generalization nor adaptive robustness.
- Remaining audit specification wording can be reconciled without numerical
  changes. Keep historical audit reports unchanged and detailed findings in the
  remediation register rather than duplicating them here.
