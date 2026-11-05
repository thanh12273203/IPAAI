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
training or the upstream generic-flow stochastic sampler. No purifier training
has started. The separately authorized continuous-PGD development pilot below
completed with verified replay. The user then authorized full continuous-PGD
evaluation, now running below; Gaussian FlowPure implementation is planned below.

## Active Continuous-PGD Evaluation

- Run: `pgd-continuous-evaluation-20261103-213437`; tmux `pgd-continuous-full`.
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
  hash. The active job is unaffected. If resuming, use a separate checkout with
  the original wrapping and verify all launch hashes; do not alter the frozen plan.
- [ ] Verify generation and replay completion, then compare matched continuous
  and isolated evaluation metrics. Preserve the original isolated corpus.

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
5. [ ] Complete the separately frozen continuous evaluation above and its replay.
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
training stays cancelled. This is a plan only; no purifier implementation or
training has started. Gaussian training still requires learning a flow on nuScenes.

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

- [ ] **3a — Model, loss and numerical contract.** Put the velocity network and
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

- [ ] **3b — Clean nuScenes training data and trainer.** Use all six cameras from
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
| `scripts/train_flowpure.py` | New YAML CLI; `main(...)` style, argument parsing/DDP launch under main guard like `scripts/train.py` |
| `src/engine/observation_processing.py`, `scripts/evaluate_robustness.py` | Extend processor selection, continuous histories and stochastic replicates |
| `src/attacks/pgd.py`, `src/engine/adversarial_corpus.py` | Later scoped adaptive/EOT support, preserving saved bare-detector corpus behavior |
| Owning package `__init__.py`; `tests/test_flowpure.py`, `tests/test_adversarial.py` | Exports and focused numerical/gradient/data/state/resume regressions |
| `configs/sanitization/flowpure.yaml` | One reusable YAML with named data/model/flow/train/evaluation sections |
| `logs/sanitization/flowpure/<run>/`, `outputs/sanitization/flowpure/<run>/` | Checkpoints/config/provenance versus reports/videos; no duplicated training images |

Next implementation step: **3a**. Use an isolated checkout while continuous PGD
runs, or wait for completion before changing its shared source: that job records
source hashes and imports code again during replay/resume. No new training or
GPU work is launched by this planning update. No suitable pretrained nuScenes
Gaussian-flow checkpoint is established; training this paired flow replaces the
previous generic-flow checkpoint search. Keep the detector and attack corpora fixed.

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
- Keep `pgd_continuous_evaluation.yaml` (running), `pgd_full_evaluation.yaml`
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
  evaluation is separately authorized and active above.
