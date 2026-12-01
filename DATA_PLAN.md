# Data plan (checked 2026-12-01 with scripts/probe_downloads.py)

## What was checked
| Source | Result |
|---|---|
| Vimeo-90K triplet (data.csail.mit.edu/tofu) | **HTTP 403** on the zip and on the whole directory, tried with both requests and curl. Not reachable. |
| Vimeo-90K mirrors on Hugging Face | Third-party, no licence. The largest one (`danjacobellis/vimeo90k_triplet`, 17.9 GiB) stores loose images with folder labels, not triplets with the official split. Not used. |
| DAVIS-2017 trainval 480p (ETH, official) | 0.78 GiB, supports range reads. **Planned fallback #2 from the brief.** |
| SNU-FILM (CAIN authors' Dropbox) | The full zip is 19.9 GiB, but it supports range reads. The official triplet lists (`eval_modes.zip`, 15 KB) were fetched. Hard+Extreme need 1,478 unique frames = **1.32 GiB**. All four levels need 2.35 GiB. The zip folder is `GOPRO_test_` while the lists say `GOPRO_test`, so the loader maps the name. |
| Practical-RIFE weights (`hzwer/RIFE` on Hugging Face, the author's own account) | `RIFEv4.26_0921.zip`, 22 MB. The code repo is MIT. |

## Proposed downloads (total about 2.1 GiB, or 3.2 GiB with SNU Easy/Medium)
1. **DAVIS-2017 trainval 480p**, 0.78 GiB, 90 sequences, about 6.2k frames at 854×480.
   - Triplets = consecutive frames (t-1, t, t+1), so about 6k triplets.
   - Split **by sequence**, with a fixed seed: about 70 sequences for train, 8 for val, 12 for test_id. No clip appears in two splits.
   - Cached once to uint8 `.npy` shards.
2. **SNU-FILM Hard + Extreme**, 1.32 GiB, pulled frame by frame from the remote zip. **Locked shifted test set**, hashed into `data/LOCKED_SHIFT.txt`.
   Easy + Medium (+1.03 GiB) are optional context only.
3. **RIFE v4.26 weights**, 22 MB. Frozen teacher.

## Consequences to state in the report
- The training set is about 6k triplets instead of Vimeo's 51k. With our ~3.5k-iteration budget at batch 12
  (about 42k samples), that is about 7 passes over the data, so data size is not the bottleneck. Overfitting is watched on val.
- DAVIS (24 fps, 854×480) already has more motion than Vimeo, so the gap to SNU-FILM Hard/Extreme (1280×720,
  frame gaps of 8 and 16) is smaller than in the literature. We measure it with motion histograms (§3.4) and do not assume it.
- Published numbers (Vimeo-90K PSNR) are **not directly comparable** to our test_id. The teacher is evaluated on our splits
  as the reference instead.
