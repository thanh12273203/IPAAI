Baselines: clean mAP = `0.2814`, PGD mAP = `0.1086` (degradation = `0.1728`).
Formulas: relative clean cost = `(clean_mAP - sanitized_clean_mAP) / clean_mAP`; lost-mAP recovery = `(sanitized_pgd_mAP - pgd_mAP) / (clean_mAP - pgd_mAP)`.
Quality cells report paired-seed mean ± population std (`ddof=0`); latency cells report measured `mean (p95)` ms/keyframe.
Development-selected configuration marked with `★`: sigma `0.05`, `5` Euler steps.

| Sigma | Purified-PGD mAP (2st) | Lost-mAP recovery (%) (2st) | Relative clean cost (%) (2st) | Purifier ms (2st) | Purifier+detector ms (2st) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.025 | 0.2094 ± 0.0001 | 58.35 ± 0.04 | 2.78 ± 0.31 | 628.4 (p95 636.1) | 893.6 (p95 901.3) |
| 0.05 | 0.2511 ± 0.0011 | 82.47 ± 0.61 | 6.76 ± 0.34 | 638.5 (p95 639.3) | 905.3 (p95 906.7) |
