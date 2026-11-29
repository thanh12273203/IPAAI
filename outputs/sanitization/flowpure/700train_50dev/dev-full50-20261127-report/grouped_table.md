Baselines: clean mAP = `0.2560`, PGD mAP = `0.0914` (degradation = `0.1646`).
Formulas: relative clean cost = `(clean_mAP - sanitized_clean_mAP) / clean_mAP`; lost-mAP recovery = `(sanitized_pgd_mAP - pgd_mAP) / (clean_mAP - pgd_mAP)`.
Quality cells report paired-seed mean ± population std (`ddof=0`); latency cells report measured `mean (p95)` ms/keyframe.
Development-selected configuration marked with `★`: sigma `0.025`, `2` Euler steps.

| Sigma | Purified-PGD mAP (2st) | Purified-PGD mAP (5st) | Purified-PGD mAP (10st) | Lost-mAP recovery (%) (2st) | Lost-mAP recovery (%) (5st) | Lost-mAP recovery (%) (10st) | Relative clean cost (%) (2st) | Relative clean cost (%) (5st) | Relative clean cost (%) (10st) | Purifier ms (2st) | Purifier ms (5st) | Purifier ms (10st) | Purifier+detector ms (2st) | Purifier+detector ms (5st) | Purifier+detector ms (10st) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.025 | 0.1890 ± 0.0013 ★ | 0.1834 ± 0.0011 | 0.1812 ± 0.0013 | 59.29 ± 0.79 | 55.92 ± 0.70 | 54.54 ± 0.78 | 3.54 ± 0.44 | 2.73 ± 0.57 | 2.26 ± 0.53 | 628.4 (p95 636.1) | 1602.7 (p95 1616.9) | 3212.8 (p95 3218.2) | 893.6 (p95 901.3) | 1868.0 (p95 1881.8) | 3479.9 (p95 3486.1) |
| 0.05 | 0.2192 ± 0.0009 | 0.2202 ± 0.0008 | 0.2197 ± 0.0008 | 77.63 ± 0.52 | 78.23 ± 0.51 | 77.97 ± 0.46 | 8.66 ± 0.60 | 7.04 ± 0.49 | 6.51 ± 0.47 | 638.5 (p95 639.3) | 1607.4 (p95 1608.7) | 3216.8 (p95 3219.4) | 905.3 (p95 906.7) | 1874.9 (p95 1878.2) | 3482.9 (p95 3487.1) |
| 0.1 | 0.2070 ± 0.0013 | 0.2114 ± 0.0017 | 0.2116 ± 0.0016 | 70.24 ± 0.77 | 72.91 ± 1.04 | 73.03 ± 0.96 | 17.86 ± 0.71 | 15.61 ± 0.55 | 15.38 ± 0.46 | 646.1 (p95 648.0) | 1603.2 (p95 1608.8) | 3214.0 (p95 3217.5) | 909.5 (p95 912.1) | 1867.5 (p95 1872.8) | 3478.0 (p95 3483.5) |
| 0.2 | 0.1535 ± 0.0024 | 0.1625 ± 0.0027 | 0.1636 ± 0.0035 | 37.75 ± 1.48 | 43.22 ± 1.62 | 43.89 ± 2.14 | 39.94 ± 1.02 | 36.37 ± 1.05 | 35.43 ± 1.31 | 644.2 (p95 647.7) | 1605.2 (p95 1608.6) | 3214.2 (p95 3216.3) | 910.0 (p95 913.5) | 1867.4 (p95 1874.1) | 3475.7 (p95 3478.2) |
