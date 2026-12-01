# Results (draft, filled in as sections finish)

Every number here is copied from a results file written by a script. The source file is named next to each table.

## Test sets: two separate shift axes

Both shifted sets were **locked before any training** (SHA-256 of every file in `data/LOCKED_SHIFT.txt`). They are never
used for training, tuning, thresholds or early stopping, and each is evaluated once with `--final`. Every access,
including the input-only motion analysis below, is logged in `results/final_eval_log.txt`.

| Set | What changes compared with training | What stays the same |
|---|---|---|
| **SNU-FILM Hard/Extreme** (620 triplets) | **camera and resolution / source**: mostly 1280×720 with mixed aspect ratios, GoPro and YouTube footage | motion size is similar or smaller (see table) |
| **Skip-frame set** `skip_k3` (687 triplets) | **motion**: inputs t−3 and t+3 with the real frame t as ground truth, so bigger motion, more occlusion and less linear motion | the scenes: built only from the 12 test_id sequences, none of which is in train or val |

k = 3 was chosen before locking, from a paired motion probe on test_id input frames (same middle frames t for every k). It is recorded
in `configs/shift_skip.yaml`. Motion grew almost linearly with k: 1.90×, 2.81×, 3.48× and 4.14× for k = 2…5. k = 3 is closest to the 3× target.

### Motion statistics (source: `results/motion_table.md`, `results/data_analysis.json`; figure `results/figures/motion_hist.png`)

Flow I0→I1 from RAFT-large (torchvision), mean magnitude per triplet. The table shows the median over triplets, raw and normalised by image size.

| Set | Shift axis | Resolution | Median motion (px) | p95 motion (px) | Median % width | Median % diagonal |
|---|---|---|---|---|---|---|
| train | training data | 854x480 | 16.9 | 28.1 | 1.98 | 1.73 |
| val | tuning | 854x480 | 7.1 | 17.1 | 0.83 | 0.72 |
| test_id | in-distribution | 854x480 | 9.8 | 17.5 | 1.15 | 1.00 |
| skip_k3 | motion (same scenes) | 854x480 | 33.5 | 52.4 | 3.92 | 3.42 |
| snu_easy | context | mixed, mostly 1280×720 | 1.4 | 4.0 | 0.13 | 0.11 |
| snu_medium | context | mixed, mostly 1280×720 | 2.8 | 8.2 | 0.28 | 0.23 |
| snu_hard | camera/resolution | mixed, mostly 1280×720 | 5.7 | 16.5 | 0.59 | 0.45 |
| snu_extreme | camera/resolution | mixed, mostly 1280×720 | 12.0 | 33.3 | 1.24 | 0.94 |

**What this shows**
- The skip-frame set is a real motion shift: 3.4× test_id and about 2× train, in raw pixels and when normalised.
- SNU-FILM Hard/Extreme is **not** a motion shift against our DAVIS training data. Normalising by image size makes it even
  clearer: Extreme has 0.71× train's motion in raw pixels but 0.54× as a share of the diagonal. DAVIS is 24 fps and we use consecutive frames;
  SNU-FILM comes from 240 fps footage with gaps of 8 and 16 frames. SNU-FILM therefore measures the camera/resolution/source shift.
- train has more motion than val and test_id (a random effect of which sequences went where). So the skip set is about 2× train, not 3×.
- Measurement note: Farnebäck (classical flow) was tried first and saturates on large motion. On the same test_id frames it reported only
  1.48× at k=3 against RAFT's 2.81×, so RAFT is used. RAFT measured a synthetic 20 px shift as 20.0 px.

## Baselines and teacher (source: `results/eval/summary.json`)

| Method | val PSNR | test_id PSNR | test_id SSIM | test_id LPIPS |
|---|---|---|---|---|
| Duplicate frame | 20.26 | 20.31 | 0.575 | 0.163 |
| Average frames | 22.43 | 22.54 | 0.613 | 0.185 |
| RIFE v4.26 teacher | 27.72 | 27.78 | 0.819 | 0.063 |
