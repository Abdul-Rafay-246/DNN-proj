| Model | Params (M) | GFLOPs @448×256 | val PSNR (autocast) | val PSNR (FP32) | val PSNR (pure FP16) | val LPIPS | Latency 720p FP32 (ms) | Latency 720p FP16 (ms) | Speed-up vs teacher (720p FP16) | Peak mem 720p FP16 (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| RIFE teacher | 5.66 | 5.1 | 34.24 | 34.24 | 34.21 | 0.0183 | 24.1 | 16.7 | 1.00× | 380 |
| student w1.0 | 3.95 | 5.3 | 34.05 | 34.05 | 34.01 | 0.0298 | 23.0 | 15.8 | 1.05× | 361 |
| student w0.75 | 2.29 | 4.3 | 33.59 | 33.59 | 33.55 | 0.0356 | 21.8 | 13.7 | 1.21× | 352 |
| student w0.5 | 1.09 | 3.5 | 32.59 | 32.59 | 32.56 | 0.0470 | 21.1 | 13.6 | 1.23× | 347 |
| w1.0 + 30% magnitude pruning | 3.95 | 5.3 | 34.02 | 34.02 | 33.98 | 0.0303 | 23.0 | 15.9 | 1.05× | 359 |
| w1.0 + 50% magnitude pruning | 3.95 | 5.3 | 33.59 | 33.59 | 33.56 | 0.0315 | 23.1 | 15.9 | 1.05× | 359 |
| slim w1.0 | 3.92 | 3.6 | 33.98 | 33.98 | 33.95 | 0.0306 | 18.5 | 15.1 | 1.11× | 359 |
| slim w0.75 | 2.27 | 2.6 | 33.46 | 33.46 | 33.43 | 0.0371 | 17.3 | 13.0 | 1.28× | 352 |
| slim w0.5 | 1.07 | 1.8 | 32.52 | 32.52 | 32.49 | 0.0467 | 16.5 | 12.8 | 1.30× | 346 |

Batched FP16 throughput (frames per second; offline processing):

| Model | GFLOPs | 720p, batch 8 (fps) | 448×256, batch 32 (fps) | speed-up vs teacher (720p b8) |
|---|---|---|---|---|
| RIFE teacher | 5.10 | 59 | 531 | 1.00× |
| student w1.0 | 5.33 | 59 | 530 | 0.99× |
| student w0.75 | 4.31 | 62 | 544 | 1.04× |
| student w0.5 | 3.53 | 65 | 560 | 1.10× |
| w1.0 + 30% magnitude pruning | 5.33 | 59 | 530 | 0.99× |
| w1.0 + 50% magnitude pruning | 5.33 | 59 | 530 | 0.99× |
| slim w1.0 | 3.65 | 70 | 647 | 1.18× |
| slim w0.75 | 2.62 | 74 | 668 | 1.25× |
| slim w0.5 | 1.84 | 79 | 693 | 1.33× |

CPU latency (FP32, median ms, batch 1) and uncertainty calibration (Spearman ρ, per-frame b vs error, val):

| Model | CPU 448×256 (ms) | CPU 1280×720 (ms) | uncertainty ρ |
|---|---|---|---|
| RIFE teacher | 76 | 732 | – |
| student w1.0 | 58 | 575 | 0.914 |
| student w0.75 | 60 | 581 | 0.948 |
| student w0.5 | 55 | 553 | 0.964 |
| w1.0 + 30% magnitude pruning | 57 | 585 | 0.941 |
| w1.0 + 50% magnitude pruning | 59 | 580 | 0.902 |
| slim w1.0 | 55 | 504 | 0.938 |
| slim w0.75 | 53 | 487 | 0.952 |
| slim w0.5 | 55 | 464 | 0.964 |

Magnitude pruning of the w1.0 student (val PSNR, FP16 autocast):

| Pruned | Conv sparsity | No fine-tune | + 3 min fine-tune | Fine-tune steps |
|---|---|---|---|---|
| 30% | 0.30 | 33.66 | 34.02 | 1529 |
| 50% | 0.50 | 33.16 | 33.59 | 1542 |

Latency at every resolution (median ms, batch 1; p90 in efficiency.json):

| Model | 448x256 FP32 | 448x256 FP16 | 854x480 FP32 | 854x480 FP16 | 1280x720 FP32 | 1280x720 FP16 |
|---|---|---|---|---|---|---|
| RIFE teacher | 6.0 | 6.7 | 12.5 | 8.9 | 24.1 | 16.7 |
| student w1.0 | 4.3 | 4.4 | 10.5 | 7.4 | 23.0 | 15.8 |
| student w0.75 | 4.2 | 4.4 | 10.0 | 7.3 | 21.8 | 13.7 |
| student w0.5 | 4.1 | 4.3 | 9.9 | 7.3 | 21.1 | 13.6 |
| w1.0 + 30% magnitude pruning | 4.2 | 4.3 | 10.5 | 7.5 | 23.0 | 15.9 |
| w1.0 + 50% magnitude pruning | 4.4 | 4.3 | 10.5 | 7.5 | 23.1 | 15.9 |
| slim w1.0 | 4.1 | 4.3 | 9.5 | 7.3 | 18.5 | 15.1 |
| slim w0.75 | 3.9 | 4.2 | 8.9 | 7.2 | 17.3 | 13.0 |
| slim w0.5 | 3.8 | 4.2 | 8.8 | 7.1 | 16.5 | 12.8 |

Pruning vs fine-tuning (Vimeo val PSNR, FP16 eval):

| Width | Pruned only (teacher weights copied) | Pruned + distilled fine-tune (5,000 it) | Recovered |
|---|---|---|---|
| student w1.0 | 30.25 | 34.05 | +3.79 dB |
| student w0.75 | 26.54 | 33.59 | +7.04 dB |
| student w0.5 | 25.95 | 32.59 | +6.64 dB |
