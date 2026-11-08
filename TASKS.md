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

RGB resize roundoff is corrected and independently accepted at `4124fd8`;
strict normalization remains intact. Audit evidence and limitations are recorded
in `REMEDIATION.md`.

The user selected the verified full-gradient classification PGD corpus as sufficient
for the next sanitization stage. Patch/localization attack code and dedicated
artifacts are removed by user request. Phase 13 identity processing and full-corpus
current-implementation replay passed all 4,814 frames. Next is Gaussian-trained
FlowPure, clarified on 2026-11-04: online Gaussian/clean pairs, not PGD-pair
training or the upstream generic-flow stochastic sampler. Purifier training has
completed. The separately authorized continuous-PGD development pilot below
completed with verified replay. The user then authorized full continuous-PGD
evaluation, now complete including independent replay. Gaussian FlowPure Steps
3a/3b (model, loss, sampler, dataset, trainer, CLI/YAML and profiling) are now
integrated into the main checkout as uncommitted changes. This TASKS.md is the
current implementation record. The reviewed 10-epoch run completed in 33.9 hours;
its artifacts remain in `.worktrees/flowpure-step1`. Next is Step 3c integration.

## Completed FlowPure Training

- User-authorized launch: 2026-11-05 21:14 UTC; tmux **`flowpure-train`**,
  physical GPUs **1 and 2**. Finished 2026-11-07 07:09 UTC with exit code 0.
- Original training checkout: `/home/thanh/IPAAI/.worktrees/flowpure-step1`; YAML:
  `configs/sanitization/flowpure.yaml`; data override: `/home/thanh/IPAAI/data`.
  All FlowPure training/profile artifact paths below are relative to that
  checkout, not main. Keep the worktree while it holds these artifacts.
- Run: **`pid161780_20261105-151516`**. Ten epochs, 2,638 updates/epoch,
  26,380 total; physical batch 4/rank, accumulation 8, global batch 64;
  FP32/TF32 off, Adam LR 0.0002, Gaussian training standard deviation 0.3.
- Console: `logs/sanitization/flowpure/training-20261105T211421Z.console.log`.
  Metadata: `logs/sanitization/flowpure/FlowVelocityUNet/<run>/`.
  Latest: `logs/sanitization/flowpure/FlowVelocityUNet/checkpoints/<run>.pt`,
  replaced every 100 updates and at epoch ends. Best: sibling `best/<run>.pt`,
  selected after epoch-end fixed-noise development validation.
- Launch settings and all 74 source hashes match the successful GPU profile.
  Preserve the source/configuration snapshots and trained weights. Code, config,
  tests and package exports were copied unchanged into main after both runs
  completed; historical snapshots were not rewritten. Do not commit without
  user approval.
- Main-checkout verification: all 24 FlowPure regressions passed, including
  CPU DDP and CLI train/resume; YAML config checking and package imports passed.
  No training or detector evaluation was launched during integration.
- Best checkpoint from main:
  `.worktrees/flowpure-step1/logs/sanitization/flowpure/FlowVelocityUNet/best/pid161780_20261105-151516.pt`.
- [x] Completed all ten epochs / 26,380 updates in **33.9 hours**. Final train
  CFM **0.0034364955**, best development CFM **0.0032133745** at epoch 10.
  Best and latest checkpoint weights match. Detection preservation and attack
  recovery remain unmeasured; CFM loss does not establish purifier efficacy.

## Completed Continuous-PGD Evaluation

- Run: `pgd-continuous-evaluation-20261103-213437`; generation and replay complete.
  Config: `configs/adversarial/pgd_continuous_evaluation.yaml`.
- All 120 evaluation scenes / 4,814 chronological frames, same frozen detector
  and attack settings as the verified pilot: CAM_FRONT, epsilon 5/255, step
  0.5/255, 80 updates, one random start, seed 42, FP32, full current-frame
  gradients, continuous committed history, zero warmup. No historical gradients.
- GPU 0 only; GPUs 1–3 were occupied at launch. Initial estimate including
  independent replay: about 96 hours, with 27–28 GiB of corpus artifacts.
  Existing workflow handles complete-scene resume and automatic verified pooling.
- Matching run roots: `{logs,outputs,data}/adversarial/bevformer_r50_epoch16/`.
  Monitor `<logging-root>/<run>/worker-0.console.log` and
  `<logging-root>/<run>/shards/worker-0/progress.json`. Keep worker shards.
- Preflight confirmed unchanged pilot source hashes, identical attack settings,
  development/evaluation separation and the full sample count.
- Source-hash difference investigated on 2026-11-04: the intentional compact
  failed-status dictionary in `src/engine/observation_processing.py` is retained.
  AST equality confirms unchanged behavior, but its bytes differ from the launch
  hash. The completed job was unaffected. For strict replay/resume, use a checkout with
  the original wrapping and verify all launch hashes; do not alter the frozen plan.
- [x] Generation and independent replay verified all **4,814 frames / 120 scenes**;
  predictions verified and metrics match exactly. Workflow runtime **90.9 hours**.
  Clean/noise/PGD mAP: **0.283382 / 0.278362 / 0.098364**, a **65.3%** relative
  PGD reduction. Final `metrics.json` and `replay_verification.json` are in the
  matching output run root. Preserve both continuous and isolated corpora.
- [ ] Compare matched continuous and isolated results without treating either
  finite-budget attack as a convergence or worst-case robustness certificate.

## Completed Continuous-PGD Development Pilot

- Run: `pgd-continuous-development-20261103-191814`, completed on GPU 0. Config:
  `configs/adversarial/pgd_continuous_development.yaml`.
- Use the frozen development smoke subset: scene-0559 (41 frames) and scene-0971
  (40 frames). All 81 chronological frames are attacked, with no clean warmup.
  Retain the completed corpus's CAM_FRONT/5/255/0.5/255/80-update/full-gradient
  recipe and frozen detector. Commit each arm's own observation once; preceding
  BEV stays detached during current-frame optimization.
- [x] Generation and independent chronological replay passed all 81 frames;
  predictions verified and replay metrics match exactly. All 81 attacks improved
  their objective; no empty targets or reported failures. Total workflow runtime
  1 h 36 min 43 s, generation 1 h 32 min 41 s, peak allocated GPU memory 6.75 GiB.
  Clean/noise/PGD mAP: 0.340735 / 0.322943 / 0.170682; relative PGD drop 49.9%.
- Reports: `metrics.json` and `replay_verification.json` in the output run root;
  matching run roots under `{logs,outputs,data}/adversarial/bevformer_r50_epoch16/`.
  Worker details are in `shards/worker-0`; log console is
  `<logging-root>/<run>/worker-0.console.log`.
- Next, if comparing temporal protocols, obtain isolated PGD on these same scenes.
  This two-scene pilot does not establish aggregate superiority over isolated PGD:
  that requires matching scene/frame coverage planned in the separately
  authorized full evaluation above. Burst, sanitizer training and adaptive attacks
  remain outside this run.

## Completed PGD — Preserve Its Artifacts

- Run: `pgd-full-gradient-evaluation-20261024`; 120 evaluation scenes / 4,814
  frames, generated on GPUs 1/2 with 60 scenes / 2,407 frames per worker.
- Recipe: CAM_FRONT classification, resized 450×800 RGB, epsilon 5/255,
  step 0.5/255, 80 updates, one random start, seed 42, FP32, full gradients,
  isolated clean chronological history; frozen detector weights.
- Temporal meaning: optimize each current frame against fixed clean BEV history;
  commit the clean current observation afterward. Earlier attacks do not contaminate
  later frames. Full current-frame gradients do not mean backpropagation through
  history. Saved comparison videos follow this same isolated protocol.
- Config: `configs/adversarial/pgd_full_evaluation.yaml`.
- Roots: matching run names beneath `logs/adversarial/bevformer_r50_epoch16/`,
  `outputs/adversarial/bevformer_r50_epoch16/`, and
  `data/adversarial/bevformer_r50_epoch16/`.
- Generation replay and global metric pooling passed; retain `metrics.json`,
  `replay_verification.json`, `plan.json` and `execution.json`. Preserve shards:
  canonical records reference their archives in the 27.05 GiB corpus.

## Next Active Work — Phase 13

1. [x] Identity processor and isolated comparison implemented with copied
   RGB/calibration only; 69 adversarial/metric tests passed.
2. [x] Full identity and clean/noise/PGD replay passed all 4,814 frames in about
   5 h 10 min on GPU 1. Run: `identity-full-replay-20261030-210741`; report:
   `outputs/adversarial/bevformer_r50_epoch16/<run>/identity_verification.json`.
   Identity pixels/predictions/state/metrics and historical reference metrics
   match exactly (clean/noise/PGD mAP 0.283382 / 0.281008 / 0.083919). Report,
   schedule, source/configuration hashes and original-report preservation were
   rechecked on 2026-10-31. This proves replay, not efficacy or convergence.
3. [ ] Implement Gaussian FlowPure through Steps 3a–3e below. Keep the detector
   frozen and the 120 evaluation scenes held out from sanitizer selection. Measure
   the proposed training schedule's cost before launching a long training run.
4. [ ] Compare clean, attacked, sanitized-attacked and sanitized-clean observations
   with identical schedules, decoding and the declared isolated clean prehistory.
   Report recovery, benign cost, runtime and diagnostic detection metrics.
5. [x] Complete the separately frozen continuous evaluation above and its replay.
   Use independent arm histories; isolated perturbations are not a substitute for
   attacks optimized against attacked history. Burst remains deferred.
6. [ ] Before adaptive white-box robustness claims, attack the complete
   sanitizer-plus-detector pipeline. Saved bare-detector PGD initially measures
   non-adaptive recovery only.

## Gaussian FlowPure Sub-plan — Phase 13, Steps 3–4

**Revision, 2026-11-04:** implement the paper's Gaussian-corrupted-to-clean
FlowPure, using upstream `trainer_flowpure.py --noise_type gauss` and
`defense/flowpure.py`. This supersedes the previous `flowpure_stoch.py` plan,
which instead requires a standard noise-to-image generative flow. PGD/CW-pair
training stays cancelled. Steps 3a/3b are implemented in main; the first full
purifier training run is complete, with artifacts retained in the worktree.

References: [paper v1, Section 3, Appendices A.3/B.1/C](https://arxiv.org/pdf/2505.13280v1),
[Gaussian trainer](https://github.com/DistriNet/FlowPure/blob/d55cb44ca786b2ac05f9c83177cefb0b456c017b/trainer_flowpure.py),
[noise presets](https://github.com/DistriNet/FlowPure/blob/d55cb44ca786b2ac05f9c83177cefb0b456c017b/config.py),
[RGB data/model wrappers](https://github.com/DistriNet/FlowPure/blob/d55cb44ca786b2ac05f9c83177cefb0b456c017b/utils.py),
[Gaussian sampler](https://github.com/DistriNet/FlowPure/blob/d55cb44ca786b2ac05f9c83177cefb0b456c017b/defense/flowpure.py).
Upstream revision rechecked: `d55cb44ca786b2ac05f9c83177cefb0b456c017b`.

### Fixed Mathematics and Parameters — No Noise Ablation

| Parameter | Planned value and source |
| --- | --- |
| Training noise standard deviation `sigma_max` | **0.3**, Appendix A.3 and Gaussian trainer; variance is **0.09** |
| Inference injected standard deviation `sigma` | **0.15**, a Table 1 / upstream preset; choose the lower published main-table setting to prioritize benign detail, not as a proven nuScenes optimum |
| Noise units | RGB `[0,1]` before detector normalization, matching upstream `ToTensor()` training; no `[-1,1]` conversion |
| Start time | `1 - sigma / sigma_max = 0.5` |
| Solver | 10 forward Euler intervals; `dt = 0.05`, finishing at 1 |
| Optimizer | Adam, LR `2e-4`, zero weight decay; upstream trainer |
| Effective training batch | 64 individual camera images; physical batch and accumulation resolved by profiling |

For clean image `x1`, sample `z ~ N(0,I)` and `t ~ Uniform(0,1)`:
`x0 = x1 + 0.3*z`, `xt = (1-t)*x0 + t*x1`, target velocity `u = x1-x0`.
Minimize mean squared error between `v_theta(t, xt)` and `u`. Preserve this
paired coupling; no minibatch transport rematching. The CFM path-noise parameter
is zero, distinct from the 0.3 endpoint corruption. Implement this simple loss
locally; adding the whole torchcfm stack is unnecessary.

At inference start from `y + 0.15*z` and integrate from 0.5 to 1. Here `sigma`
is injected Gaussian noise, not an estimate/bound on adversarial noise. PGD's
L-infinity budget does not become a Gaussian guarantee. Do not clip noisy training
endpoints or intermediate ODE states: that changes the stated distribution/path.
Clamp only final RGB to `[0,1]` for the detector, logging the clipped fraction;
this is an explicit local adapter choice. Reject invalid noise/time settings;
`sigma=0` is an exact identity bypass, not a purification claim.

Resolve two reference inconsistencies explicitly: Algorithm 1's printed velocity
sign conflicts with the derivative of its interpolation; use `x1-x0`, as in
[the CFM implementation](https://github.com/atong01/conditional-flow-matching/blob/main/torchcfm/conditional_flow_matching.py).
Upstream `flowpure.py` evaluates N intervals but divides by N-1; use successive
time-grid differences, with tests for the endpoint. Do not copy its global RNG
resets, inference detaches, or approximate backward path into adaptive evaluation.
The diffusion config's `sigma_max=50` is unrelated to Gaussian FlowPure's 0.3.

### Implementation Sequence

- [x] **3a — Model, loss and numerical contract.** Put the velocity network and
    Gaussian sampler in `src/models/flowpure.py`. Use one shared, time-conditioned
    residual U-Net for RGB velocity, GroupNorm/SiLU and sinusoidal time embeddings.
    Proposed resource adaptation: width 64, channel multipliers `[1,2,2,4]`, two
    residual blocks per scale, no dense spatial attention. This is smaller than
    upstream DDPM++ (width 128, eight blocks per scale); label it a FlowPure
    adaptation, not architecture/checkpoint parity. Preserve attribution/licenses
    for any adapted source. Train at 450x800 with reversible right/bottom padding
    to 456x800 for three downsampling stages; unpad output and exclude padded
    pixels from loss. No resolution reduction, crop/tiling inference, or calibration
    changes. Keep noise, time interpolation, solver and MSE reductions in FP32.
    Start with FP32 network execution; any later AMP choice requires equivalence
    checks and recorded precision. Test path endpoints/velocity sign, exact Euler
    interval, sigma=0 identity, RGB range, rectangular shape and input gradients.
    Implemented locally with no copied upstream source. Explicit noise or a local
    generator preserves replay; output includes per-image clipping fractions.
    Fourteen focused tests cover the numerical contract, camera-batch independence
    and finite-difference agreement through all ten solver steps. CPU checks do
    not establish GPU memory/runtime, trained efficacy or adaptive robustness.
    Step 3a did not change detector/attack integration.

- [x] **3b — Clean nuScenes training data and trainer.** Use all six cameras from
    the 700 official training scenes only, with the frozen deterministic resize.
    Build an image-only view of keyframe metadata using existing data utilities;
    flatten camera images without loading BEV history, detector targets or LiDAR.
    Generate Gaussian pairs online, with no saved noisy image corpus. Reserve the
    existing 30 development scenes for validation and the 120 evaluation scenes
    for final reports; never split adjacent frames randomly across partitions.
    Reuse `Trainer` infrastructure through `FlowPureTrainer` for optimizer/DDP,
    logging and checkpoints; keep CFM-specific batches/loss/validation in the
    subclass. Proposed fixed local horizon: 10 epochs, shorter than the paper's
    300k updates and explicitly not reproduction. Benchmark a few representative
    optimizer updates and full six-camera inference first, then publish the time
    and memory estimate before any long training launch. Do not assume Gaussian
    pair generation makes full-resolution U-Net training cheap. Preserve exact
    effective-batch accounting, partial accumulation, sampler/RNG state and
    reproducible resume. Save best/last with bounded retention; choose best by
    fixed-noise development CFM loss, followed by the detector check in 3d.

    - [x] `FlowPureDataset` loads one clean camera keyframe at a time with the
      existing deterministic resize, without labels/history/LiDAR. The 700/30/120
      split is enforced. Installed-data inspection confirmed **168,780 training
      camera images** and **7,230 development images**, with valid 450x800 RGB.
    - [x] `FlowPureTrainConfig` and `FlowPureTrainer` implement FP32 online pairs,
      Adam defaults, sample-weighted accumulation including partial windows,
      DDP, fixed per-image validation noise/time, best/latest checkpoints and
      deterministic epoch permutations with mid-epoch resume. Pair RNG is keyed
      by seed/epoch/image identity, independent of rank, batching and prefetch.
      Metadata records effective batch, sampler padding and data/runtime contracts.
      Source image identity uses metadata hashes and paths/sizes/mtime; images
      must remain immutable. Resume retains the run directory and best artifact.
    - [x] Focused CPU regressions cover partition/chain checks, resize parity,
      physical-batch versus accumulated updates, exact mid-/end-epoch resume
      (including changed loader worker count), fixed validation pairs, and
      two-process Gloo accumulation/validation/resume. On 2026-11-05, the focused
      FlowPure/model/loss/adversarial suites plus shared trainer-hook/resize checks
      passed **158 tests**, with **3 CUDA tests skipped**. The broader existing
      dataset/trainer suite reached its 240-second limit without a reported test
      failure; it was not completed. No learned robustness claim.
    - [x] `scripts/train_flowpure.py` and `configs/sanitization/flowpure.yaml`
      support config checking, direct/DDP launches and checkpoint resume. Default
      execution profiles and exits; `--train` explicitly starts training. Resolve
      accumulation to **64 images globally**, rejecting non-divisible settings.
      Profiling shares training update code and restores model/optimizer/scheduler,
      RNG and loader generators. The final FlowPure checks passed **24 tests**,
      including CPU DDP, profiler failure restoration and CLI train/resume.
    - [x] Full-resolution profile on idle physical GPUs **1 and 2** completed;
      PGD stayed on GPU 0. Physical batch **4/rank**, accumulation **8**, strict
      FP32 with TF32 disabled: **2,638 updates/epoch**, **26,380 over 10 epochs**.
      Measured mean update **4.424 s**; estimate **32.42 h training + 1.04 h
      validation = 33.46 h**, excluding startup/checkpoint I/O/preemption and
      changing contention. Peaks: **25.62 GiB allocated / 38.57 GiB reserved per
      GPU**. Ten-step six-camera purification: **3.17 s/keyframe**, excluding
      decode/detector/video; this is cost profiling, not trained efficacy.
      Report: `outputs/sanitization/flowpure/pid3351814_20261105-125706/runtime_estimate.json`.
      Metadata: `logs/sanitization/flowpure/FlowVelocityUNet/pid3351814_20261105-125706/`;
      console: `logs/sanitization/flowpure/profile-20261105-two-gpu.console.log`.
      All paths are in the isolated checkout. No training checkpoints were saved.
    - [x] Complete the reviewed 10-epoch run on GPUs 1/2; see Completed FlowPure
      Training above. Use the epoch-10 best checkpoint for development acceptance
      checks; no detector-based purifier efficacy evaluation has run yet.

- [ ] **3c — Six-camera and temporal integration.** Apply the same learned purifier
    independently to every camera at each keyframe, without oracle attack-camera
    selection. This first purifier is image-based; BEVFormer supplies temporal
    fusion. No extra recurrent purifier, temporal smoothing, cross-view warping or
    trust gate. Use independent local noise streams by sample/camera/replicate,
    stable under camera micro-batching, and paired streams for sanitized-clean and
    sanitized-attacked comparisons. Extend the existing processor evaluator to
    continuous replay: each arm commits its own processed observation, with scene
    and gap resets. Preserve the existing isolated clean-prehistory contract as a
    separately labeled evaluation. Tests must verify independent memory, no label
    leakage, camera order, seed replay and scene resets. Current identity helper
    is isolated-only and detaches images; it cannot serve adaptive attacks unchanged.

- [ ] **3d — Fixed-setting development checks, then evaluation.** No sigma grid
    or architecture sweep. Check Gaussian reconstruction, finite flow, retained
    small-object detail, six-camera runtime and benign detection cost on development
    data before a full evaluation. These are acceptance checks, not parameter
    ablations; if destructive, report failure rather than retune on evaluation data.
    Evaluate clean, noise control, PGD, sanitized-clean and sanitized-PGD on exact
    paired schedules, keeping the detector frozen. Start on the 81-frame continuous
    pilot; after acceptance use the full verified corpus. Use three independently
    seeded full-trajectory replicates as a declared cost adaptation; report each
    replicate's metrics and mean/spread, never merge detections or select the best
    draw per frame. Log mAP/per-class AP, mATE/mASE/mAOE, clean cost, recovery,
    latency, memory and clipping. NDS/velocity/attribute metrics stay unavailable.
    Independent camera noise may create flicker; inspect chronological six-camera
    predictions without interpreting raw adjacent-frame pixel differences as motion
    inconsistency. Save reports and a small number of videos, not per-frame PNGs.

- [ ] **3e — Adaptive white-box evaluation.** Differentiate through the actual ten
    Euler steps, final clamp, detector normalization and full decoder gradients.
    Freeze both models' weights; optimize input RGB only, using EOT across fresh
    reparameterized noise draws. Preserve fixed preceding state throughout current
    PGD trials and commit only the selected processed frame. Attack success must
    be checked with fresh purification draws. Verify fixed-noise gradients against
    finite differences and use activation checkpointing if needed, not silent
    BPDA/identity or a five-step surrogate. EOT convergence and attack-budget checks
    are required before adaptive robustness claims; if unstable, assess a suitable
    DiffHammer-style gradient selection separately. Gaussian training alone proves
    neither cross-attack generalization nor full-gradient robustness. Saved attacks
    against the bare detector measure non-adaptive recovery only.

### Planned Files and Artifacts

| Location | Action |
| --- | --- |
| `src/models/flowpure.py` | New shared velocity U-Net and differentiable Gaussian/Euler purifier |
| `src/loss/flow_matching.py` | New paired CFM path/velocity loss |
| `src/utils/data/flowpure_dataset.py` | New clean camera-image view reusing nuScenes metadata and resize |
| `src/configs/flowpure_config.py` | New strict model/noise/training/evaluation configuration |
| `src/engine/flowpure_trainer.py` | New task-specific subclass of generic Trainer |
| `src/engine/flowpure_runtime.py` | Runtime/memory profiling with training-state restoration |
| `scripts/train_flowpure.py` | New YAML CLI; `main(...)` style, argument parsing/DDP launch under main guard like `scripts/train.py` |
| `src/engine/observation_processing.py`, `scripts/evaluate_robustness.py` | Extend processor selection, continuous histories and stochastic replicates |
| `src/attacks/pgd.py`, `src/engine/adversarial_corpus.py` | Later scoped adaptive/EOT support, preserving saved bare-detector corpus behavior |
| Owning package `__init__.py`; `tests/test_flowpure.py`, `tests/test_flowpure_training.py`, `tests/test_adversarial.py` | Exports and focused numerical/gradient/data/state/resume regressions |
| `configs/sanitization/flowpure.yaml` | One reusable YAML with named data/model/flow/train/evaluation sections |
| `logs/sanitization/flowpure/<run>/`, `outputs/sanitization/flowpure/<run>/` | Checkpoints/config/provenance versus reports/videos; no duplicated training images |

Next code step: **3c — six-camera and temporal processor integration**, using
the epoch-10 best FlowPure checkpoint at the path above. Continue implementation
in main; the worktree remains for historical artifacts. Step 3d starts with development
reconstruction/benign detection checks and the 81-frame continuous pilot, then
the full corpus after acceptance. Preserve trained weights, frozen attack inputs
and historical source snapshots; no further training is required before 3c.

### Config Cleanup Candidates — Nothing Deleted

- Optional now: `configs/adversarial/pgd_full_gradient_check.yaml`, if rerunning
  the completed 12-frame calibration is no longer needed. Reports retain resolved
  settings; no CLI default references this file.
- Optional after retaining the pilot recipe in run snapshots:
  `configs/adversarial/pgd_continuous_development.yaml`. Prefer keeping it until
  FlowPure's development comparison is done, since the pilot is the next fixture.
- Historical `configs/adversarial/frozen/pgd-primary-phase10-20261011/` belongs to
  the retained detached-gradient corpus; keep its YAML/decision while preserving
  that experiment's provenance. It is not the current full-gradient configuration.
- `pgd_sweep.yaml` and `pgd_sweep_development.yaml` are legacy/default sweep
  templates, still referenced by CLI defaults and README. Retire them only together
  with those references; deleting the YAMLs alone breaks documented commands.
- Keep `pgd_continuous_evaluation.yaml` (retained corpus), `pgd_full_evaluation.yaml`
  (retained corpus/replay), `clean.yaml`, `pgd.yaml`, `train_BEVFormer.yaml`, and
  scene manifests. The old 180/20 manifest still supports the documented demo.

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

- Phase 12 burst PGD and further temporal sweeps remain deferred; full continuous
  evaluation is complete and recorded above.
