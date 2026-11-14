# Sigma 0.05 development review

Reports: `flowpure-noise-development-20261109-082234-sigma005-seed{42,43,44}`.
Comparison: `flowpure-development-20261108-031136-seed{42,43,44}` (sigma 0.15).
All conditions use the frozen epoch-10 purifier, ten Euler intervals, six cameras
and continuous per-arm memory on the same 81 development frames.

## Class-level results

Arithmetic means of full-trajectory AP across seeds; no pooled detections.

| Class | Clean | Purified clean, sigma 0.15 | Purified clean, sigma 0.05 | Purified PGD, sigma 0.05 |
| --- | --- | --- | --- | --- |
| barrier | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| bicycle | 0.402346 | 0.203791 | 0.339587 | 0.322933 |
| bus | 0.655828 | 0.591600 | 0.614875 | 0.551637 |
| car | 0.525327 | 0.497351 | 0.526177 | 0.519833 |
| construction_vehicle | 0.225143 | 0.172253 | 0.207949 | 0.196215 |
| motorcycle | 0.545459 | 0.295158 | 0.471646 | 0.418966 |
| pedestrian | 0.333932 | 0.268829 | 0.318326 | 0.250833 |
| traffic_cone | 0.477905 | 0.362139 | 0.455396 | 0.463145 |
| trailer | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| truck | 0.241411 | 0.237121 | 0.248594 | 0.223815 |

Barrier and trailer have no ground-truth examples in this subset. Their zero AP
must not be interpreted as observed class-specific purifier failure.

At sigma 0.05, motorcycle purified-clean AP is 0.479602 / 0.504033 / 0.431302;
bicycle AP is 0.370765 / 0.307863 / 0.340132. The remaining loss is not uniform:
car and truck mean AP are preserved, but bicycles, motorcycles and buses lose AP.
For bicycles, clean versus purified-clean AP at the 0.5 m matching threshold is
0.385957 versus 0.256045, while at 2 m it is 0.393595 versus 0.380474. This is
consistent with a localization contribution, but does not identify its cause.
Motorcycle AP also falls at 4 m (0.868527 to 0.722319), so tight-threshold
localization alone does not explain all observed degradation.

Clean versus purified-clean mean mATE is 0.675906 versus 0.723809 m; mAOE is
0.604633 versus 0.656027 rad. Matched populations differ. Reconstruction MSE is
0.00013843 and mean clipping is 0.2599%; neither certifies detection preservation.
Lower sigma helps overall recovery but not every attacked class: pedestrian and
bus sanitized-PGD AP are lower at 0.05 than 0.10. Do not assume a universally
monotonic relationship between lower noise and adversarial recovery.

## Video review

Both seed-42 six-camera videos decode all 81 frames. Visually inspected frames
1, 21, 41, 42, 61 and 81, plus consecutive CAM_FRONT frames 59–63 against the
sigma-0.15 baseline and clean input. At the fixed display threshold 0.25:

- The clean motorcycle prediction near the left curb is still absent at sigma
  0.05 in frame 59, but returns in frames 60–63. Its displayed confidence is
  approximately 0.46 / 0.58 / 0.43 / 0.85 versus clean 0.88 / 0.78 / 0.81 / 0.92.
  Sigma 0.15 had lost or changed this prediction throughout these frames.
- The dense front-camera false-detection pattern induced by PGD is reduced in
  sampled purified views, but residual detections remain at sigma 0.05.
- Large vehicles remain visibly detected in many views. Class/box differences
  also appear at the first scene frame, when no preceding state exists; not every
  prediction discrepancy can therefore be attributed to accumulated history.

These are rendered prediction comparisons, not verified per-object matches.
Only seed 42 has saved videos; it is also the most favorable aggregate clean-cost
replicate, so the inspection does not establish consistency across seeds.
Compressed/resized videos cannot quantify raw-image texture loss or distinguish
current-frame distortion from temporal accumulation. Temporary inspection images
are under `/tmp`; no frame PNGs were added to outputs.

## Diagnostic decision

The review supports a paired history diagnostic before another training study:
use the exact same purified current RGB in (a) continuous purified history and
(b) independently reconstructed clean prehistory. Preserve the continuous arm as
the deployment result and the 5% clean-cost gate. The clean-history arm is only
an explanatory control, not a replacement evaluation or evidence of deployed
robustness. Compare all three seeds. If clean prehistory substantially closes the
gap, investigate sensitivity to accumulated input changes; if it does not, focus
on current-frame preservation/numerical integration. A mixed result supports both
contributions. No conclusion about their relative importance is available yet.
