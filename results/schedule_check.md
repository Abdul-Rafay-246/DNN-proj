| Config | val PSNR @ 300 | val PSNR @ 1500 |
|---|---|---|
| student_base | 33.96 | 33.80 |
| abl_loss_l1 | 32.06 | 33.88 |
| abl_no_distill | 32.92 | 33.56 |
| abl_crop128 | 33.94 | 33.70 |
| abl_no_aug | 33.86 | 33.67 |

Spearman rho = 0.00; same best config: False; sign flips (>0.10 dB at 1500): [('abl_loss_l1', 'abl_no_distill'), ('abl_loss_l1', 'abl_crop128'), ('abl_loss_l1', 'abl_no_aug')]
**Verdict: FAIL**
