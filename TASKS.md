# TASKS.md — Active Work

Read this file and `AGENTS.md` each session. Keep current actions and decisions
here; detailed measurements belong in experiment artifacts. Audit dispositions
remain in [REMEDIATION.md](docs/audits/REMEDIATION.md). Historical reports and
source snapshots must not be rewritten to match newer code.

Six-camera video layout is standardized through `CAMERA_DISPLAY_ORDER`:
front-left/front/front-right above back-left/back/back-right. The reference-grid
demo was reordered and verified across all 40 frames; the other eleven existing
six-camera videos already match. Dataset indexing and experiment metrics are unchanged.

## Current Position — Phase 13, Step 3d

The epoch-16 BEVFormer detector is frozen. Full-gradient isolated and continuous
PGD corpora, independent replay, and the identity-processor check are complete.
Gaussian FlowPure model/training Steps 3a/3b are committed at `e2fb40e`; the
10-epoch purifier is trained. Step 3c six-camera integration is implemented;
Step 3d's baseline and six lower-noise development evaluations are complete.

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
remains on hold. Baseline per-class and sampled-video review is complete.
The lower-noise comparison completed without errors; all six runs verified 81
frames and exactly matched saved reference metrics. Three-seed means:

| Inference sigma | Sanitized-clean mAP | Sanitized-PGD mAP | Relative clean cost | Lost-mAP recovery |
| --- | --- | --- | --- | --- |
| 0.10 | 0.289222 | 0.283847 | 15.12% | 66.55% |
| 0.05 | 0.318255 | 0.294738 | 6.60% | 72.95% |

Sigma 0.05 improves both measures but still fails the agreed 5% mean clean-cost
gate. Only seed 42 passes individually; do not select that draw. Neither setting
is accepted for full evaluation. Sigma 0.05 video/per-class review is complete;
the temporal-history diagnostic is complete with the same frozen weights.
Mean sanitized-clean mAP is **0.327468 with clean prehistory** versus **0.318255
with purified history**, a 0.009213 difference. The control retains a 3.89% clean
cost versus 6.60% in deployment. All three seeds improve with clean prehistory:
temporal accumulation contributes to the observed deficit, but does not explain
all of it. This control does not qualify the deployed purifier for acceptance.
The paired 20-versus-10 Euler-interval check is complete. Twenty intervals gives
mean sanitized-clean/PGD mAP **0.319205 / 0.293737**, versus **0.318255 / 0.294738**
at ten intervals. Clean cost remains **6.32%**, above the 5% gate, while
purification time doubles (3.15 to 6.32 seconds per six-camera keyframe).
Retain ten intervals as the development reference; no setting is accepted.
These diagnostics do not justify further solver refinement as the next remedy.
The matched-control fine-tuning study is complete: both arms reached 1,000
updates and all six paired evaluations passed reference checks. Uniform/late-time
fine-tuning produced mean clean mAP **0.320384 / 0.320222**, PGD mAP
**0.297425 / 0.296695**, and clean cost **5.97% / 6.02%**. Neither passes the
5% gate; late-time emphasis did not outperform the control in this pilot.
Comparison: `outputs/sanitization/flowpure/flowpure-finetune-development-20261109-153544-comparison.json`.
Parent and fine-tuned weights remain retained. Cleanup removed the two completed
fine-tunes' optimizer checkpoints; their final weights still support inference,
but equivalent optimizer resume is no longer available for those trials.
Do not automatically extend them. The interrupted four-epoch DDPM++ run was
discarded at the user's request, including its update-500 checkpoint and metadata.
Fresh DDPM++ training completed four epochs / 10,552 updates; epoch 4 is best.
Paired DDPM++ development evaluation is complete: mean clean cost is 6.58%,
above the 5% gate. Keep the uniformly fine-tuned compact U-Net as the working
baseline; preserve DDPM++ evidence without extending its training. Fresh compact
cosine training and its requested result regeneration are complete. Its mean
clean cost at sigma 0.05 is 5.83%, slightly better than fine-tuning but still above
the 5% gate. The approved sigma-0.025 pilot passes with 1.45% clean cost and
52.48% recovery. Broader development confirmation passed with 3.90% clean
cost and 55.31% recovery. The user selected continuous-only evaluation;
three full continuous replicates are now running/queued. Isolated artifacts
remain historical diagnostics. Retain both compact checkpoints.

## Next Actions — Compact U-Net with Cosine Decay

1. [x] Prepare `configs/sanitization/flowpure_cosine.yaml`: fresh initialization,
   ten epochs / 26,380 updates, Adam 2e-4 with cosine decay to 5e-5 over optimizer
   updates, zero weight decay and no optimizer reset or warmup. Retain width 64,
   `[1,2,2,4]`, two blocks/scale, 450x800 RGB, Gaussian sigma_max 0.3, uniform
   time, velocity MSE, seed 42 / validation seed 43, FP32 and TF32 off.
2. [x] Launch on two available GPUs: physical batch 4 per GPU, accumulation 8,
   effective batch 64. The first waiter expired without starting training.
   Restarted the unchanged approved configuration on idle GPUs 2/3 in tmux
   `flowpure-cosine` at 2026-11-15 20:55 UTC. All 78 recorded input hashes
   matched before launch; no duplicate training job or existing compute process
   occupied those GPUs. Launch status and console:
   `logs/sanitization/flowpure/cosine/cosine-train-20261115-205541-launch.json`
   and sibling `cosine-train-20261115-205541.console.log`.
   Completed 2026-11-17 06:49 UTC with exit code zero after 33.90 h:
   ten epochs / 26,380 updates. Epoch 10 is best, with train CFM 0.00343153
   and development CFM 0.00323893. Run `pid704246_20261115-145626` is under
   `logs/sanitization/flowpure/cosine/FlowVelocityUNet/`; retain its best/final
   weights, resumable checkpoint and metadata. Outputs belong under
   `outputs/sanitization/flowpure/cosine/`. CFM alone does not establish better
   purification than retained baselines.
3. [x] Evaluate the best fixed-noise CFM checkpoint on the same 81-frame continuous
   fixture, with inference sigma 0.05, ten Euler intervals, camera batch 4 and
   seeds 42/43/44. Compare against original and uniformly fine-tuned compact
   weights. Completed all three trajectories with exact saved-reference checks.
   Mean clean/PGD mAP is 0.320854 / 0.299775, clean cost 5.83%, and recovery
   75.91%; fine-tuned values were 0.320384 / 0.297425, 5.97%, and 74.53%.
   The numerical gain is small and does not pass the unchanged 5% mean gate.
   Seeds 42/43/44 have clean costs 3.84% / 6.33% / 7.34%; do not select a seed.
   Requested regeneration ran on GPUs 2/3. Prefix:
   `cosine-development-20261117-154331` under the cosine log/output roots.
   Regenerated the isolated CAM_FRONT videos for scenes 0012/0013 under
   `pgd-full-gradient-scenes-0012-0013-cosine-seed42`, keeping their original
   detector weights and clean history. Seed 42 also exports six-camera development
   videos. All four videos decode completely (40/40/81/81 frames); settings and
   scene-video frame identities match prior exports. Retain prior results;
   held-out videos are qualitative inspection only. Reports: `-summary.json`,
   `-comparison.json`/CSV, `-comparison-per-class.csv`, and
   `-comparison-verification.json`. The user approved the conditional sequence
   below; no full/adaptive run starts before development acceptance.
4. [x] **Lower-noise comparison.** Freeze the cosine epoch-10 checkpoint and
   evaluate `configs/sanitization/flowpure_cosine_sigma0025.yaml` on the same
   81-frame continuous fixture, seeds 42/43/44, ten Euler intervals and camera
   batch four. Only inference sigma changes to 0.025. Compare with the completed
   sigma-0.05 report; no retraining or attack regeneration for this comparison.
   Predeclared progression criteria: mean relative clean cost <= 5% and recovery
   of >= 50% of lost mAP. The recovery floor operationalizes useful recovery;
   it is not a statistical confidence bound or robustness guarantee. Do not
   select a favorable seed or change thresholds after seeing results.
   Completed all three seeds with exact saved-reference checks; mean clean/PGD
   mAP 0.335785 / 0.259925, clean cost 1.45%, recovery 52.48%. Both gates pass,
   but recovery drops materially from 75.91% at sigma 0.05. Treat this as a
   clean-preservation/recovery tradeoff, not dominance or adaptive robustness.
   Prefix:
   `cosine-sigma0025-development-20261117-161217` under the cosine log/output
   roots. The `-comparison.json`/CSV and `-summary.json` retain all seeds.
   Additional user-requested comparisons at sigma 0.10 and 0.20 launched on
   2026-11-17 16:46 UTC in separate sessions `flowpure-cosine-sigma010` (GPU 2)
   and `flowpure-cosine-sigma020` (GPU 3). Each processes seeds 42/43/44
   sequentially on the same 81-frame fixture, checkpoint, ten Euler intervals
   and camera batch four. YAMLs: `flowpure_cosine_sigma010.yaml` and
   `flowpure_cosine_sigma020.yaml` under `configs/sanitization/`.
   Prefixes: `cosine-sigma010-development-20261117-164649` and
   `cosine-sigma020-development-20261117-164649` under the cosine log/output
   roots. Both sessions completed all three seeds, passed saved-reference checks,
   and exited. They shared GPU capacity with PGD without stopping it. Report:
   `cosine-inference-sigma-comparison-20261117-164649.json`/CSV including
   sigmas 0.025/0.05/0.10/0.20, with checkpoint/reference identity checks.
   Sigma 0.10 costs 15.16% clean mAP with 67.55% recovery; sigma 0.20 costs
   30.69% with 37.78% recovery. Neither passes the clean-cost gate. Sigma 0.05
   retains the strongest measured recovery; sigma 0.025 remains the only
   tested setting passing both progression criteria on this fixture.
   These diagnostic runs do not alter the active sigma-0.025 confirmation.
5. [x] **Broader development confirmation, conditional on Step 4.** Confirm the
   unchanged candidate across the frozen 30 development scenes. Only two scenes
   currently have continuous PGD, so generate and independently replay a named
   development corpus using the frozen attack recipe and original partition.
   Record runtime/storage projections before launch. Evaluate all three seeds
   and apply the same gates on the exact broader subset. Freeze weights, sigma,
   solver, seeds and protocol before using held-out evaluation scenes.
   Projection for 1,205 development frames on two GPUs: about 23 h generation
   and replay, 6.8 GiB corpus, then 5–6 h paired evaluation. Details and full-run
   projection: `outputs/sanitization/flowpure/cosine/cosine-sigma0025-sequence-projection.json`.
   Started 2026-11-17 16:35 UTC on GPUs 2/3 in tmux
   `flowpure-cosine-confirmation`. Launch/status/commands:
   `logs/sanitization/flowpure/cosine/cosine-sigma0025-confirmation-20261117-163531-launch.json`.
   Corpus: `pgd-continuous-development-confirmation-20261117-163531` under
   `{data,logs,outputs}/adversarial/bevformer_r50_epoch16/`. The new YAML
   `configs/adversarial/pgd_continuous_development_confirmation.yaml` changes
   only the existing frozen subset from smoke to development. The launcher
   generates and independently verifies both shards, then evaluates seeds
   42/43/44 and stops dependent stages if the same gates fail.
   Completed generation and exact replay verification for all 1,205 frames.
   All three purifier evaluations completed and passed saved-reference checks.
   Mean clean cost 3.90% and lost-mAP recovery 55.31% pass both gates.
   Decision recorded in `-development-summary-gate.json`; configuration was
   frozen at 2026-11-18 05:54 UTC before starting held-out evaluation.
6. [ ] **Full continuous paired evaluation.** Evaluate the retained continuous
   120-scene / 4,814-frame corpus with three replicates,
   independent arm memory, reference verification, benign cost and recovery.
   Preserve missing official NDS components and record runtime/memory.
   Sigma 0.025 and weights remain frozen from development acceptance; no held-out
   result will be used to retune settings. On 2026-11-18 the user removed isolated
   evaluation from the active plan. The previous coordinator and isolated seeds
   42/43 were stopped; seed 44 was cancelled before starting. Their partial
   status records are marked cancelled, and artifacts/provenance are retained.
   New tmux session `flowpure-continuous-eval` started 2026-11-18 14:06 UTC
   on GPUs 2/3, initially with continuous seeds 42/43 and seed 44 queued. Prefix:
   `cosine-continuous-evaluation-20261118-140655` under the cosine log/output
   roots. The launch JSON links to the superseded coordinator and preserves
   the original frozen selection. The user then requested concurrent execution:
   seeds 42/43 continue without restarting on GPUs 2/3, and seed 44 now runs on
   free GPU 1. Supervisor tmux: `flowpure-continuous-parallel`. The old coordinator
   is suspended to prevent its queued duplicate; the supervisor monitors all
   three reports, retires the old coordinator after its workers exit, and writes
   the combined summary. Resource changes are in the launch JSON's
   `three_gpu_execution` record. Expected remaining time: roughly 11–12 h,
   subject to measured throughput and contention.
   Full-corpus metrics remain pending; adaptive implementation has not started.
7. [ ] **Adaptive PGD/EOT, after non-adaptive acceptance.** Implement and test
   the currently missing defended attack path through the actual differentiable
   purifier and detector. Verify fixed-noise image gradients, exact solver/clamp,
   EOT draws, budget projection, frozen weights and detached preceding memory;
   run a bounded development sufficiency check before scaling. Never substitute
   the no-gradient replay adapter or claim adaptive robustness from saved PGD.
   This implementation remains pending and will use the same continuous
   deployment protocol. The current launcher stops after non-adaptive evaluation;
   it does not launch an unverified adaptive path.

## DDPM++ Study and Remaining Evaluation Gates

1. [x] **Implement an explicit DDPM++ velocity model.** The new `DDPMPlusPlus` in
   `src/models/flowpure.py` uses BigGAN residual down/up-sampling, dense skip
   connections, positional time conditioning, GroupNorm, near-zero residual/output
   projections, dropout and exact single-head spatial attention. The model factory
   selects `compact` or `ddpmpp`; old configs/checkpoints default to compact.
   Preserve strict architecture checks and the existing dataset/trainer/replay path.
   This is the DDPM++ architecture trained with Gaussian flow matching, not a new
   diffusion objective or a replacement for BEVFormer's ResNet50 backbone.
2. [x] **Verify and profile the resource-sized configuration.**
   `configs/sanitization/flowpure_ddpmpp.yaml`: width 96, multipliers `[1,2,2,4,4]`,
   two encoder blocks and three decoder blocks per scale, attention at stride 16
   and the bottleneck, query chunks of 256, dropout 0.1. There are 68,069,091
   parameters. Padding maps 450x800 to 464x800, then crops output back; the
   coarsest map is 29x50. No attention above 4,096 spatial tokens is permitted.
   Two RTX PRO 6000 GPUs, physical batch 2, accumulation 16, global image batch
   64, FP32 and TF32 off: measured **17.08 s/update**, **37.10 GiB allocated /
   46.51 GiB reserved per GPU**. The requested four epochs project to
   **51.3 h (2.14 days)**, scaled from the original ten-epoch profile,
   including validation but excluding startup/checkpoint I/O/preemption and
   changing contention. Six-camera, ten-interval purification takes **9.48 s**,
   excluding detector/decode. No real-time inference claim is supported.
   Report: `outputs/sanitization/flowpure/ddpmpp/pid3184089_20261109-193741/runtime_estimate.json`.
   All **92 FlowPure/training/adversarial tests passed**, including dense-versus-
   chunked attention gradients, dropout resume, CPU DDP and both model-loading paths.
   The profile restored its temporary updates and saved no trained weights.
   A real two-keyframe/six-camera integration check also passed through the frozen
   detector with continuous purified history and finite outputs. Joint inference
   peak: 4.06 GiB allocated / 6.78 GiB reserved. This used untrained purifier
   weights and establishes interface compatibility only; no mAP claim follows.
   Report: `outputs/sanitization/flowpure/ddpmpp/bevformer_integration.json`.
   Profiling emitted nonfatal PyTorch DDP efficiency warnings (unused-parameter
   scanning and a 1x1-convolution gradient layout); measured cost includes them.
3. [x] **Complete the fresh four-epoch training.** Keep Gaussian
   sigma_max 0.3, uniform time, velocity MSE and Adam 2e-4 with zero weight decay.
   The requested full horizon is four epochs / 10,552 updates to limit training
   cost (about 1.5 times the compact U-Net's measured 33.9 h). No EMA, feature loss,
   alternative noise schedule or dataset change is included in this architecture
   comparison. Compact weights cannot initialize or resume DDPM++; start a new run.
   The required training-only overfit check passed: 200 disposable updates on a
   fixed 128x128 camera crop reduced CFM from 0.09011 to 0.000287 (99.68%). Its
   weights were discarded. Report: `outputs/sanitization/flowpure/ddpmpp/training_preflight.json`.
   The first launch stopped after update 500 without completing epoch validation.
   Its checkpoint, metadata and launcher records were deleted at the user's
   request; equivalent resume is no longer available. The host rebooted after
   launch, but the exact interruption cause/time is not established.
   Fresh training launched 2026-11-11 17:31 UTC from commit `096e11a` with the
   same YAML, no weight initialization/resume and no hyperparameter overrides.
   Tmux: `flowpure-ddpmpp`; physical GPUs 2/3. Expected full duration is about
   51.3 h, subject to I/O and cluster contention. Launch record:
   `logs/sanitization/flowpure/ddpmpp/ddpmpp-train-20261111-173121-launch.json`.
   New metadata and weights are under `logs/sanitization/flowpure/ddpmpp/DDPMPlusPlus/`.
   Run identifier: `pid699241_20261111-113205`; saved settings match the YAML
   resolved for two GPUs. Completed 2026-11-13 21:41 UTC in 52.17 h. Epoch 4
   is best: train CFM 0.00354221, development CFM 0.00323564. The final report is
   `<run>/final.json`; `best/<run>.pt` and `final/<run>.pt` contain identical,
   finite weights, and the final SHA256 matches the report. Latest resumable
   state remains at `checkpoints/<run>.pt`. Both workers exited and released
   GPUs 2/3. The paired development evaluation below was launched separately.
4. [x] **Evaluate trained DDPM++ on the paired development fixture.** Use all six
   cameras, sigma 0.05, ten Euler intervals, seeds 42/43/44 and each arm's own
   continuous purified history. Compare against the original and uniformly
   fine-tuned compact models. Keep the 5% mean clean-cost gate (clean mAP at least
   0.323698 on the 81-frame fixture); report all seeds and recovery, not only CFM.
   Neither a larger model nor Gaussian reconstruction establishes robustness.
   Started 2026-11-14 00:09 UTC in tmux `flowpure-ddpmpp-eval`: seeds 42/43
   on GPUs 2/3, then seed 44 on the first available worker. Prefix:
   `ddpmpp-development-20261114-000900` under both
   `logs/sanitization/flowpure/ddpmpp/` and `outputs/sanitization/flowpure/ddpmpp/`.
   The launch JSON records exact commands; each seed retains its status JSON.
   Use epoch-4 best weights from run `pid699241_20261111-113205`; seed 42 also
   saves clean/PGD six-camera comparison videos. All three seeds completed 81
   frames and passed exact saved-reference checks, taking 28–29 minutes each.
   Reports: `-summary.json` and `-comparison.json`/CSV. Mean purified-clean/PGD
   mAP is 0.318306 / 0.296908, clean cost 6.58%, lost-mAP recovery 74.23%.
   All three seeds fail the clean-cost gate. This is similar to original compact
   clean preservation and below the uniformly fine-tuned compact result.
   Purification takes 9.39 s/keyframe versus about 3.15 s for original compact.
   The comparison export initially rejected camera batches of two versus four;
   this reporting-only check was corrected with the difference recorded explicitly.
   Inference was not rerun or altered; batch-size numerical equivalence was not
   measured on these trained weights. Source reports and scientific identity
   checks remain intact. No broader/full run is queued. The approved follow-up
   is the compact cosine training above.
The remaining evaluation gates are tracked in Steps 5–7 above: broader
development is complete, full continuous evaluation is active, and adaptive
PGD/EOT remains pending. Do not schedule new DDPM++ or isolated evaluations.

## Fixed Experimental Contracts

- Active development, full-corpus and adaptive evaluation use continuous PGD
  with each arm's own chronological processed history. Isolated corpora and
  reports remain diagnostics; preserve their labels and do not delete them
  merely because they are no longer part of the active evaluation plan.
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
  The explicitly named late-time fine-tuning arm changes only the time sampling
  distribution relative to its matched control; fixed-noise validation stays uniform.
- Inference starts at `y + sigma*z`, at `1-sigma/sigma_max`, and integrates to 1
  using successive Euler time-grid differences. Do not clip noisy endpoints or
  intermediate states. Clamp only final RGB and report clipping. Injected Gaussian
  sigma is not a bound or guarantee for adversarial perturbations.
- Use one shared image-only velocity model for all six cameras, without oracle camera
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

- Requested CAM_FRONT PGD-versus-purified videos for scenes 0012/0013 are in
  `outputs/sanitization/flowpure/finetune_control/pgd-full-gradient-scenes-0012-0013-uniform-seed42/`.
  Each has 40 frames plus prediction/provenance JSON. They retain the original
  videos' best detector weights and isolated clean history, using uniform
  fine-tuned FlowPure at sigma 0.05. Held-out qualitative inspection only;
  these scenes must not guide purifier selection. Original videos are unchanged.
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
  Last recorded verification: 73 FlowPure/adversarial tests passed, including the
  optional history control; six visualization and 24 focused training checks
  passed previously. These verify
  implementation behavior, not adaptive robustness or development acceptance.

## Retired Directions and Scientific Limits

- **Cancelled:** patch/localization attacks, including temporal patches; code and
  dedicated artifacts were removed. Do not revive their old tasks or commands.
- **Superseded:** deterministic PGD/CW-pair FlowPure training and the generic
  noise-to-image `flowpure_stoch.py` route. Gaussian-paired training is the chosen
  sanitizer. Remove these alternatives from the implementation backlog.
- **Not scheduled:** burst PGD, extra temporal/camera/native-resolution sweeps,
  joint sequence attacks, broad noise/architecture searches, library migration
  to `flow_matching`, and unbounded architecture searches or detector-aware retraining.
  DDPM++ development is complete and further training is not scheduled. The
  approved compact cosine run changes optimization while retaining its architecture.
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
