# TASKS.md — Current Status and Handoff

Read alongside `AGENTS.md` each session. Preserve original run snapshots and
historical audit reports. Detailed measurements belong in experiment artifacts;
audit dispositions remain in [REMEDIATION.md](docs/audits/REMEDIATION.md).

## Current status

The scoped pipeline is complete: frozen detector, continuous classification PGD,
independent replay, Gaussian FlowPure training and full paired evaluation.
All four inference sigmas (0.025/0.05/0.1/0.2), each with seeds 42/43/44, cover
the same 120 evaluation scenes / 4,814 frames and pass reference checks.
No new training, attack generation or evaluation study is scheduled.

Current deliverables:

- [x] Export the four-sigma table, per-seed/per-class statistics and reference
  plots for a separate Manim repository. Keep units, formulas, source hashes and
  uncertainty interpretation with the exports.
- [x] Compact project status and update README workflows for the completed system,
  with animated demo previews, the final results table and reference plots.
  GIF previews preserve the shared detection-class palette used by the MP4s.
- [x] Verify all existing six-camera artifacts with rear row
  back-right/back/back-left; retain front-left/front/front-right above.
- [x] Verify the new scene-0013 video: 40 frames at 2 fps, square BEV prediction
  panel on the left matching the height of the six-camera grid. Clean observations
  and frozen epoch-16 detector, as requested. Verified 40 frames at 2 fps;
  BEV panel 408x408, camera grid 960x408. Shared BEV displays use forward-up
  orientation (`horizontal=-ego y`, `vertical=ego x`). The demo uses solid
  class/confidence-labeled boxes, matching PGD comparisons, without a footer
  legend. Output:
  `outputs/demo/scene-0013-clean-bev-six-camera.mp4`.

Final statistics/narrative: `outputs/sanitization/flowpure/cosine/final_report/`.
The numerical JSON/CSV handoff and checkpoint-derived architecture excerpt are
explicit Git exceptions. Presentation importers read `statistics.json`, not
sentences in this evolving task document. Full local reports are required only
to regenerate and re-verify the exports.
Authoritative combined comparison:
`outputs/sanitization/flowpure/cosine/cosine-continuous-sigma-comparison-20261119-012346.json`.
Sigma 0.025 remains development-selected (30 scenes / 1,205 frames; predeclared
mean clean cost <=5% and lost-mAP recovery >=50%). Sigma 0.05 gives the strongest
observed recovery in the additional held-out comparison; do not retroactively
retune the selected setting using these results.

## Frozen experimental contract

- Detector: completed epoch-16 ResNet-50 BEVFormer-Lite, 450x800 images, 100x100
  BEV, width 256, six encoder layers, six decoder layers and 300 queries.
  Identity/config: `logs/adversarial/bevformer_r50_epoch16/frozen/source.json`.
  Portable checkpoint-derived excerpt:
  `outputs/sanitization/flowpure/cosine/final_report/frozen_detector.json`.
- Dataset: 700 training scenes; official validation split partitioned into 30
  sanitizer-development and 120 evaluation scenes. The detector previously
  monitored all 150 validation scenes; these are not untouched detector test data.
  Manifest: `configs/adversarial/scenes.json`.
- PGD: CAM_FRONT classification, RGB Linf 5/255, step 0.5/255, 80 updates,
  one random start, seed 42, FP32 and full current-frame decoder gradients.
  Continuous zero-warmup history, detached during each frame's optimization;
  commit only the selected observation. No gradient through previous frames.
- Purifier: compact width-64 U-Net, multipliers `[1,2,2,4]`, two blocks/scale;
  ten epochs / 26,380 updates, global batch 64, Adam 2e-4 decaying to 5e-5.
  Clean/Gaussian pairs: `x0=x1+0.3*z`, `xt=(1-t)*x0+t*x1`, uniform time,
  target velocity `x1-x0`, MSE; sigma_max is standard deviation, not variance.
- Inference: all six cameras, `y+sigma*z` at `t=1-sigma/sigma_max`, ten Euler
  intervals to 1, final-only RGB clamp, camera batch four, FP32/TF32-off purifier.
  Noise is sample/camera/seed keyed and paired across purified arms. Each arm
  commits its own processed history; reset at scene boundaries and gaps.
- Frozen cosine best checkpoint:
  `logs/sanitization/flowpure/cosine/FlowVelocityUNet/best/pid704246_20261115-145626.pt`.
  SHA256: `91e2e23c49fca67eb5c5341431d2499a387ccdc8fa3ae41b0516c324a465b636`.
- Keep direct-scaling geometry, target filtering, decoding and detector weights
  unchanged. Sigma changes purifier noise, not the saved attack budget.

## Evidence and artifact map

PGD roots: `{data,logs,outputs}/adversarial/bevformer_r50_epoch16/<run>/`.
Retain perturbations, referenced shards, manifests, source/config snapshots and
metric/replay certificates. Do not relabel isolated data as continuous.

| Run | Purpose |
| --- | --- |
| `pgd-continuous-evaluation-20261103-213437` | Primary 120-scene corpus; generation and independent replay complete |
| `pgd-continuous-development-confirmation-20261117-163531` | 30-scene development corpus and independent replay |
| `pgd-continuous-development-20261103-191814` | Two-scene / 81-frame development fixture |
| `pgd-full-gradient-evaluation-20261024` | Historical isolated full-gradient corpus; retained diagnostic |
| `pgd-primary-phase10-20261011-evaluation` | Historical detached-gradient isolated corpus |
| `identity-full-replay-20261030-210741` | Exact identity/reference verification for 4,814 isolated frames |

Cosine purifier roots: `{logs,outputs}/sanitization/flowpure/cosine/`.

- Development selection: `cosine-sigma0025-confirmation-20261117-163531-development-summary.json`
  and sibling `-gate.json`; selection froze before held-out evaluation.
- Sigma 0.025 full evaluation: `cosine-continuous-evaluation-20261118-140655-summary.json`.
- Remaining full summaries: `cosine-continuous-sigma{005,010,020}-evaluation-20261119-012346-summary.json`.
- Per-seed directories retain metrics, diagnostics and source/configuration metadata.
  Finished console logs were removed; authoritative reports remain.
- Historical isolated CAM_FRONT videos for scenes 0012/0013 use their recorded
  best detector weights and clean history. They are qualitative diagnostics,
  not the continuous evaluation or a basis for setting selection.
- The continuous PGD launch predates an intentional AST-equivalent wrapping
  change in `observation_processing.py`. Preserve original source hashes;
  later evaluations record their own provenance and reference compatibility.

## Retained historical studies and boundaries

- Keep `.worktrees/flowpure-step1`: original compact training artifacts remain
  there under `logs/sanitization/flowpure/FlowVelocityUNet/`, run
  `pid161780_20261105-151516`. Its best weights and resumable checkpoint remain.
- Uniform/late-time fine-tuning and 10-versus-20 Euler-interval studies are
  completed diagnostics under `outputs/sanitization/flowpure/`. Fine-tuned final
  weights remain; their optimizer checkpoints were intentionally deleted.
- DDPM++ training/evaluation is complete under `{logs,outputs}/sanitization/flowpure/ddpmpp/`;
  run `pid699241_20261111-113205`, development prefix
  `ddpmpp-development-20261114-000900`. Retain evidence; no extension scheduled.
  The earlier interrupted update-500 run was deliberately deleted.
- Patch/localization attacks and deterministic PGD-trained purifier directions
  are retired. Adaptive PGD/EOT was removed by user request. Burst recovery,
  native-resolution attacks, sequence backpropagation, further architecture
  searches and library migration are not scheduled.
- AUD-001–005 and RGB-range fixes remain verified; AUD-006 correction was declined.
  AUD-011 official metric parity and AUD-012 worst-case attack sufficiency remain
  limitations, not gates for this completed local paired comparison.
- Results establish recovery against saved bare-detector PGD, not adaptive,
  physical-world, cross-attack or certified robustness. NDS/mAVE/mAAE remain
  unavailable. Three purifier seeds do not establish scene-level uncertainty.
