| Model | Params (M) | GFLOPs @448×256 | val PSNR (autocast) | val PSNR (FP32) | val PSNR (pure FP16) | val LPIPS | Latency 720p FP32 (ms) | Latency 720p FP16 (ms) | Speed-up vs teacher (720p FP16) | Peak mem 720p FP16 (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| RIFE teacher | 5.66 | 5.1 | 34.24 | 34.24 | 34.21 | 0.0183 | 24.7 | 15.7 | 1.00× | 334 |
| student w1.0 | 3.95 | 5.3 | 34.05 | 34.05 | 34.01 | 0.0298 | 23.3 | 14.4 | 1.09× | 316 |
| student w0.75 | 2.29 | 4.3 | 33.59 | 33.59 | 33.55 | 0.0356 | 22.6 | 15.0 | 1.05× | 309 |
| student w0.5 | 1.09 | 3.5 | 32.59 | 32.59 | 32.56 | 0.0470 | 22.5 | 15.0 | 1.05× | 303 |
| w1.0 + 30% magnitude pruning | 3.95 | 5.3 | 34.02 | 34.02 | 33.98 | 0.0303 | 24.1 | 14.4 | 1.09× | 316 |
| w1.0 + 50% magnitude pruning | 3.95 | 5.3 | 33.59 | 33.59 | 33.56 | 0.0315 | 23.2 | 14.1 | 1.11× | 316 |

CPU latency (FP32, median ms, batch 1) and uncertainty calibration (Spearman ρ, per-frame b vs error, val):

| Model | CPU 448×256 (ms) | CPU 1280×720 (ms) | uncertainty ρ |
|---|---|---|---|
| RIFE teacher | 111 | 1022 | – |
| student w1.0 | 79 | 801 | 0.914 |
| student w0.75 | 90 | 796 | 0.948 |
| student w0.5 | 126 | 915 | 0.964 |
| w1.0 + 30% magnitude pruning | 124 | 826 | 0.941 |
| w1.0 + 50% magnitude pruning | 62 | 602 | 0.902 |

Magnitude pruning of the w1.0 student (val PSNR, FP16 autocast):

| Pruned | Conv sparsity | No fine-tune | + 3 min fine-tune | Fine-tune steps |
|---|---|---|---|---|
| 30% | 0.30 | 33.66 | 34.02 | 1529 |
| 50% | 0.50 | 33.16 | 33.59 | 1542 |

Latency at every resolution (median ms, batch 1; p90 in efficiency.json):

| Model | 448x256 FP32 | 448x256 FP16 | 854x480 FP32 | 854x480 FP16 | 1280x720 FP32 | 1280x720 FP16 |
|---|---|---|---|---|---|---|
| RIFE teacher | 7.8 | 9.5 | 12.6 | 10.6 | 24.7 | 15.7 |
| student w1.0 | 5.2 | 5.8 | 10.6 | 8.7 | 23.3 | 14.4 |
| student w0.75 | 7.7 | 8.0 | 11.0 | 9.5 | 22.6 | 15.0 |
| student w0.5 | 5.1 | 5.6 | 12.2 | 8.3 | 22.5 | 15.0 |
| w1.0 + 30% magnitude pruning | 5.2 | 5.8 | 10.5 | 10.6 | 24.1 | 14.4 |
| w1.0 + 50% magnitude pruning | 4.4 | 4.5 | 10.5 | 7.7 | 23.2 | 14.1 |

Pruning vs fine-tuning (Vimeo val PSNR, FP16 eval):

| Width | Pruned only (teacher weights copied) | Pruned + distilled fine-tune (5,000 it) | Recovered |
|---|---|---|---|
| student w1.0 | 30.25 | 34.05 | +3.79 dB |
| student w0.75 | 26.54 | 33.59 | +7.04 dB |
| student w0.5 | 25.95 | 32.59 | +6.64 dB |
