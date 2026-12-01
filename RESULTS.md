# Results (draft, filled in as sections finish)

Every number here is copied from a results file written by a script. The source file is named next to each table.

## Data roles (decided 2026-12-01, before any reported training)

| Role | Set | Notes |
|---|---|---|
| train | Vimeo-90K triplet, 15,000 triplets from the official train list (seed 0) | official zip via Colab, integrity-checked (`results/data_checks/vimeo_integrity.txt`) |
| val | 5% of the Vimeo train subset, held out by clip group | **all** tuning, early stopping, model choice, thresholds and temperature |
| test_id | official Vimeo test list (3,782 triplets) | evaluated once for the chosen models |
| **locked shift 1** | SNU-FILM Hard/Extreme | camera, resolution and motion (720p, GoPro/YouTube) |
| **locked shift 2** | DAVIS test_id, 12 clips | real-world video, different source |
| **locked shift 3** | DAVIS skip-frame set (t−3, t, t+3) on the same 12 clips | motion shift on identical scenes |
| context only | the other 78 DAVIS clips | **used during development** (see Limitations), so they are not a clean test |

All three shift sets are hash-locked in `data/LOCKED_SHIFT.txt`. Reading them without `--final` raises an error, and every
access (including input-only motion analysis) is logged in `results/final_eval_log.txt`.

The skip-frame set uses k = 3, chosen before locking from a paired RAFT motion probe on input frames only.
Motion grew 1.90×, 2.81×, 3.48× and 4.14× for k = 2…5 (`configs/shift_skip.yaml`).

### Motion statistics
*To be regenerated with Vimeo included* (`scripts/analyze_data.py` → `results/motion_table.md`). The DAVIS-era version
showed that SNU-FILM Hard/Extreme has **less** motion than DAVIS train, raw and normalised by the image diagonal
(Extreme 0.94% vs train 1.73%), while the skip set has 3.42%. Against Vimeo (448×256, small motion) this is expected to change.

## Efficiency result: the student is a pruned + distilled RIFE (Phase 3: two strategies)

**Why it is needed (evidence: `results/dev_runs/README.md`).** Our first student was a 2.1M-param RIFE-style network trained
from scratch. With our budget it collapsed to frame averaging: on DAVIS val it scored 22.3–22.5 dB (averaging: 22.43),
with mean flow 0.25 px against the teacher's 7.15 px and a constant 0.5 blend mask. Output distillation, flow distillation
(weights 0.01–1.0), a 5× learning rate, no augmentation, looser gradient clipping and fp32 vs bf16 all left the flow
below 0.6 px within 300–500 steps. Learning correspondences from scratch needs far more training than ~3 GPU-hours.

**What the student is**
1. **Structured pruning of depth:** it keeps 3 of RIFE's 5 coarse-to-fine flow blocks (scales 1/16, 1/4, 1/1).
2. **Structured pruning of width:** each kept block keeps the `width` fraction of its channels with the highest importance
   (|β| × L1 norm of each residual filter). Whole channels are removed, so the network is genuinely smaller and faster.
3. **Knowledge distillation:** fine-tuning with ground-truth losses + the teacher's output **and** flow.
4. **New:** a refinement + uncertainty head (zero-initialised, so training starts from the pruned teacher's output).

Sizes: width 1.0 / 0.75 / 0.5 = 3.95M / 2.29M / 1.09M params, against the teacher's 5.66M.
Numbers on Vimeo val/test_id and the Pareto plot follow in §7.

## Baselines and teacher on DAVIS (development era; source `results/eval/summary.json`)
These DAVIS test_id numbers were computed **before** DAVIS test_id was locked. They are kept for transparency and will be
replaced by the single `--final` evaluation.

| Method | DAVIS val PSNR | DAVIS test_id PSNR | test_id SSIM | test_id LPIPS |
|---|---|---|---|---|
| Duplicate frame | 20.26 | 20.31 | 0.575 | 0.163 |
| Average frames | 22.43 | 22.54 | 0.613 | 0.185 |
| RIFE v4.26 teacher | 27.72 | 27.78 | 0.819 | 0.063 |

Vimeo baselines and the student target (≥ +2 dB over the best non-learned baseline on Vimeo test_id) are pending the data.

## Limitations (kept up to date)
- **DAVIS used in development.** DAVIS train/val (78 clips) were used to debug the student collapse and to choose the
  teacher-initialised design and the loss weights (flow distillation 0.1, gradient clip 10). They are reported as
  context only, never as a clean test.
- **DAVIS test_id exposure before locking.** Before DAVIS test_id became a locked shift set it was evaluated: baselines/teacher,
  the collapsed from-scratch runs, and two 500-iteration check runs (27.16 dB at width 1.0, 24.93 dB at width 0.5).
  The decision to adopt the teacher-initialised student was made from a **val** check (zero-shot 25.69 dB vs 22.89 dB
  averaging on 64 val triplets) and was implemented **before** those test_id numbers existed. No choice used them.
  They were, however, seen and quoted, so DAVIS test_id is not a perfectly untouched set. From this point on,
  development numbers come from val only, and DAVIS test_id is evaluated once with `--final`.
- **The student inherits the teacher.** "Student vs teacher" measures the cost of compression, not learning from zero.
- **Motion estimator.** Farnebäck saturated on large motion, so all motion statistics use RAFT (a separate pretrained model).
