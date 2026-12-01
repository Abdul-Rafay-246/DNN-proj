| Config | n | val PSNR | val SSIM | val LPIPS | train min | Δ val PSNR vs base | beyond seed noise? |
|---|---|---|---|---|---|---|---|
| base (Charb+census, distill, 256², full aug) | 3 | 33.77 ± 0.05 | 0.9514 ± 0.0008 | 0.0306 ± 0.0002 | 3.9 ± 0.1 | – | – |
| L1 only | 3 | 33.90 ± 0.02 | 0.9517 ± 0.0003 | 0.0307 ± 0.0009 | 2.6 ± 0.0 | +0.13 | yes |
| no distillation | 3 | 33.63 ± 0.06 | 0.9501 ± 0.0009 | 0.0318 ± 0.0005 | 3.3 ± 0.1 | -0.14 | yes |
| 128² crops | 3 | 33.76 ± 0.05 | 0.9512 ± 0.0004 | 0.0300 ± 0.0004 | 1.9 ± 0.3 | -0.02 | no |
| no augmentation | 3 | 33.85 ± 0.18 | 0.9523 ± 0.0015 | 0.0302 ± 0.0004 | 4.0 ± 0.1 | +0.08 | no |

Best config on **val** PSNR: `abl_loss_l1`. Chosen on val only.
