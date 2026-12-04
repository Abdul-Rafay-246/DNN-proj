# CPU routing experiment

Source: `vimeo_val`. Data seeds: [0]; timing repeats: 3.
These data seeds are not independent model training runs. Models are frozen. Quality includes fallback frames.

| Method | PSNR mean ± sample SD | SSIM mean | Median-pair latency mean ± SD (ms) | Neural calls/pair |
|---|---|---|---|---|
| duplicate | 23.05 ± n/a | 0.7158 | 0.03 ± n/a | 0.000 |
| average | 25.82 ± n/a | 0.7534 | 0.47 ± n/a | 0.000 |
| farneback | 32.62 ± n/a | 0.9317 | 45.58 ± n/a | 0.000 |
| student | 34.03 ± n/a | 0.9529 | 82.97 ± n/a | 1.000 |
| slim | 33.44 ± n/a | 0.9464 | 64.33 ± n/a | 1.000 |
| student_policy | 33.95 ± n/a | 0.9490 | 83.34 ± n/a | 1.000 |
| adaptive | 33.95 ± n/a | 0.9490 | 86.11 ± n/a | 1.000 |
| no_static | 33.95 ± n/a | 0.9490 | 86.62 ± n/a | 1.000 |
| global_only | 33.95 ± n/a | 0.9490 | 87.02 ± n/a | 1.000 |
| no_cut | 33.95 ± n/a | 0.9490 | 87.07 ± n/a | 1.000 |
| no_uncertainty | 34.03 ± n/a | 0.9529 | 86.45 ± n/a | 1.000 |

Quality: all 781 pairs. Latency: 100 fixed, randomly selected pairs, 3 repeats per method/pair. Latency excludes prediction-cache reuse. Cached and uncached emitted pixels were checked for exact agreement on the timing subset.

Inspect by_condition.csv: static fixtures can inflate aggregate PSNR (exact matches are capped at 100 dB).
The Pareto plot excludes static/cut fixtures. Cut ground truth uses left hold, a test convention rather than recovered cut timing.
Histogram distances are heuristics, not calibrated probabilities. Low-light/blur/noise/JPEG retain clean midpoint targets.
Synthetic improvements do not establish natural-video accuracy, calibration, or superiority to the RIFE teacher.
Use validation footage to choose thresholds; freeze the config before one final evaluation on untouched sequences.
Inspect failures/ and fill in cause, evidence and proposed fix for at least five cases.
