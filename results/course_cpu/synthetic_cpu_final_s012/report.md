# CPU routing experiment

Source: `synthetic`. Data seeds: [0, 1, 2]; timing repeats: 3.
These data seeds are not independent model training runs. Models are frozen. Quality includes fallback frames.

| Method | PSNR mean ± sample SD | SSIM mean | Median-pair latency mean ± SD (ms) | Neural calls/pair |
|---|---|---|---|---|
| duplicate | 35.79 ± 0.50 | 0.5403 | 0.01 ± 0.00 | 0.000 |
| average | 30.31 ± 0.55 | 0.5315 | 0.09 ± 0.02 | 0.000 |
| farneback | 37.36 ± 1.56 | 0.8155 | 10.88 ± 0.59 | 0.000 |
| student | 29.47 ± 1.95 | 0.6420 | 21.42 ± 1.62 | 1.000 |
| slim | 27.65 ± 1.88 | 0.5966 | 19.48 ± 2.91 | 1.000 |
| student_policy | 28.20 ± 2.04 | 0.5684 | 21.15 ± 1.94 | 1.000 |
| adaptive | 40.50 ± 2.04 | 0.6345 | 19.22 ± 3.49 | 0.818 |
| no_static | 36.17 ± 2.04 | 0.6345 | 21.56 ± 2.01 | 0.909 |
| global_only | 39.17 ± 1.71 | 0.6340 | 16.95 ± 1.23 | 0.727 |
| no_cut | 32.53 ± 2.04 | 0.5684 | 20.11 ± 2.49 | 0.909 |
| no_uncertainty | 41.78 ± 1.96 | 0.7082 | 19.30 ± 1.79 | 0.818 |

Inspect by_condition.csv: static fixtures can inflate aggregate PSNR (exact matches are capped at 100 dB).
The Pareto plot excludes static/cut fixtures. Cut ground truth uses left hold, a test convention rather than recovered cut timing.
Histogram distances are heuristics, not calibrated probabilities. Low-light/blur/noise/JPEG retain clean midpoint targets.
Synthetic improvements do not establish natural-video accuracy, calibration, or superiority to the RIFE teacher.
Use validation footage to choose thresholds; freeze the config before one final evaluation on untouched sequences.
Inspect failures/ and fill in cause, evidence and proposed fix for at least five cases.
