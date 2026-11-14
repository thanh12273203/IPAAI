# FlowPure development baseline review

Baseline: `flowpure-development-20261108-031136`, inference sigma 0.15,
checkpoint epoch 10, seeds 42/43/44, 81 frames from two development scenes.
This review accompanies the two lower-noise evaluations; no weights changed.

## Quantitative findings

| Class | Clean AP | PGD AP | Purified clean AP | Purified PGD AP |
| --- | --- | --- | --- | --- |
| Bicycle | 0.402346 | 0.118792 | 0.203791 | 0.202915 |
| Motorcycle | 0.545459 | 0.346193 | 0.295158 | 0.291927 |
| Pedestrian | 0.333932 | 0.000000 | 0.268829 | 0.267616 |
| Car | 0.525327 | 0.444152 | 0.497351 | 0.495741 |

Values are arithmetic means of full-trajectory metrics across the three seeds,
not pooled predictions. Bicycle and motorcycle clean AP suffer much more than
car AP. Motorcycle purified-PGD AP is also below unpurified-PGD AP.

Clean versus purified-clean mATE is 0.675906 versus 0.767700 m; mAOE is
0.604633 versus 0.797420 rad. True-positive populations can differ, so these
are not paired per-object error changes. Mean clipped-value fractions are
0.2936% for purified-clean and 0.2433% for purified-PGD; small aggregate fractions
do not rule out a localized effect. Reconstruction MSE about 0.000434 does not
establish preservation of detection-relevant detail.

## Qualitative inspection and limits

Inspected seed-42 clean/purified-clean and PGD/purified-PGD six-camera video
frames 1, 21, 41, 42, 61 and 81, covering both scenes and their boundary.
Also inspected consecutive CAM_FRONT frames 59–63 at the saved video resolution.
The clean video shows a motorcycle box near the left curb in frames 59–62;
the purified panels lack that displayed box at score threshold 0.25. At frame
63 the purified panel shows a pedestrian label near that location instead.
This is a visible prediction discrepancy, not an independently verified
per-object ground-truth match. Large vehicles remain visibly detected in many
sampled views. In the attacked-video samples, purification removes much of the
dense front-camera false-detection pattern.

The videos are compressed and resized with prediction overlays. These samples
cannot establish the cause (smoothing, noise, numerical integration, or temporal
state changes), prove full-video temporal consistency, or measure raw-image
texture loss. No frame PNGs were saved to outputs; inspection images are temporary.

## Follow-up

Evaluate sigma 0.10 and 0.05 with unchanged checkpoint, ten Euler intervals,
all six cameras and seeds 42/43/44. Retain identical per-camera noise seeds and
continuous schedules. Compare the above classes and sampled frames in addition
to overall metrics. The comparison criterion is at most 5% relative clean-mAP
loss (mean sanitized-clean mAP at least 0.323698), then maximize mean
sanitized-PGD mAP among qualifying settings. Do not choose an unacceptable
setting merely because it wins among the candidates. Broader development
confirmation remains required before evaluation-set selection is frozen.
