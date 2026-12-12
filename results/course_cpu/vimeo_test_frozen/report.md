# CPU routing experiment

Source: `vimeo_test`. Data seeds: [0]; timing repeats: 3.
These data seeds are not independent model training runs. Models are frozen. Quality includes fallback frames.

| Method | PSNR mean ± sample SD | SSIM mean | Median-pair latency mean ± SD (ms) | Neural calls/pair |
|---|---|---|---|---|
| duplicate | 22.79 ± n/a | 0.7149 | 0.02 ± n/a | 0.000 |
| average | 25.61 ± n/a | 0.7545 | 0.39 ± n/a | 0.000 |
| farneback | 32.11 ± n/a | 0.9298 | 44.25 ± n/a | 0.000 |
| student | 33.38 ± n/a | 0.9504 | 83.26 ± n/a | 1.000 |
| slim | 32.83 ± n/a | 0.9443 | 62.11 ± n/a | 1.000 |
| student_policy | 33.16 ± n/a | 0.9389 | 82.11 ± n/a | 1.000 |
| adaptive | 33.16 ± n/a | 0.9389 | 85.71 ± n/a | 1.000 |
| no_static | 33.16 ± n/a | 0.9389 | 85.30 ± n/a | 1.000 |
| global_only | 33.16 ± n/a | 0.9389 | 85.16 ± n/a | 1.000 |
| no_cut | 33.16 ± n/a | 0.9389 | 85.41 ± n/a | 1.000 |
| no_uncertainty | 33.38 ± n/a | 0.9504 | 84.72 ± n/a | 1.000 |

Quality: all 3782 pairs. Latency: 100 fixed, randomly selected pairs, 3 repeats per method/pair. Latency excludes prediction-cache reuse. Cached and uncached emitted pixels were checked for exact agreement on the timing subset.

Inspect by_condition.csv: static fixtures can inflate aggregate PSNR (exact matches are capped at 100 dB).
The Pareto plot excludes static/cut fixtures. Cut ground truth uses left hold, a test convention rather than recovered cut timing.
Histogram distances are heuristics, not calibrated probabilities. Low-light/blur/noise/JPEG retain clean midpoint targets.
Synthetic improvements do not establish natural-video accuracy, calibration, or superiority to the RIFE teacher.
Use validation footage to choose thresholds; freeze the config before one final evaluation on untouched sequences.
Inspect failures/ and fill in cause, evidence and proposed fix for at least five cases.
