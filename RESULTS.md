# Results (draft, filled in as sections finish)

Every number here is copied from a results file written by a script. The source file is named next to each table.

## Data roles (decided 2026-12-01, before any reported training)

| Role | Set | Notes |
|---|---|---|
| train | Vimeo-90K triplet, 15,000 triplets from the official train list (seed 0) | full official set from a Kaggle mirror (official server returned 403; see README), integrity-checked (`results/data_checks/vimeo_integrity.txt`) |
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

### Motion statistics (source: `results/motion_table.md`, `results/data_analysis.json`)
RAFT flow between the two input frames. Shown: median over up to 300 sampled triplets per set; resolution is width×height.

| Set | Role / shift axis | Resolution | Median motion (px) | p95 motion (px) | % width | % diagonal |
|---|---|---|---|---|---|---|
| vimeo_train | training data | 448×256 | 5.7 | 10.9 | 1.26 | 1.10 |
| vimeo_val | tuning | 448×256 | 5.2 | 10.8 | 1.15 | 1.00 |
| vimeo_test | test_id | 448×256 | 5.1 | 11.0 | 1.13 | 0.98 |
| davis_test | LOCKED: real-world video / source | 854×480 | 9.8 | 17.5 | 1.15 | 1.00 |
| skip_k3 | LOCKED: motion | 854×480 | 33.5 | 52.4 | 3.92 | 3.42 |
| snu_hard | LOCKED: camera / resolution | mostly 1280×720 | 5.7 | 16.5 | 0.59 | 0.45 |
| snu_extreme | LOCKED: camera / resolution | mostly 1280×720 | 12.0 | 33.3 | 1.24 | 0.94 |
| davis_dev78 | context only | 854×480 | 11.8 | 19.7 | 1.39 | 1.21 |

**The raw and normalised numbers tell different stories, so both are reported.**
- **In raw pixels**, every shift set moves more than the training data:
  - SNU Extreme 2.1× (12.0 vs 5.7 px), with p95 3.1×;
  - DAVIS test_id 1.7×;
  - skip set 5.9×.
  This matters for a flow network, because its search range is fixed in pixels at each pyramid level.
- **Normalised by the image size**, SNU Hard/Extreme moves *less* than Vimeo train (0.45% / 0.94% vs 1.10% of the diagonal), and DAVIS test_id is about the same (1.00%). So SNU-FILM is mainly a **resolution / camera** shift, not a "faster objects" shift.
- **The skip set is the only motion shift in both senses**: 3.42% of the diagonal is 3.1× the training data.

The two shift axes therefore stay separate: SNU-FILM / DAVIS = source and resolution; skip set = motion.

![motion](results/figures/motion_hist.png)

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

### Efficiency results (source: `results/efficiency.md`, `results/efficiency.json`, `results/prune_finetune.json`; Vimeo **val**)
All latencies were measured in one session on an otherwise idle RTX 5060 Laptop GPU: batch 1, 20 warm-up + 100
timed runs, median, CUDA-synchronised. Inputs are padded internally to a multiple of 64.

| Model | Params | GFLOPs (448×256) | val PSNR | val LPIPS | 720p FP16, b=1 (ms) | 720p FP16, b=8 (fps) | CPU 720p FP32 (ms) |
|---|---|---|---|---|---|---|---|
| RIFE teacher | 5.66M | 5.10 | 34.24 | 0.018 | 16.7 | 59 | 732 |
| Student, full head, w1.0 (**final**) | 3.95M | 5.33 | 34.05 | 0.030 | 15.8 | 59 | 575 |
| Student, full head, w0.75 | 2.29M | 4.31 | 33.59 | 0.036 | 13.7 | 62 | 581 |
| Student, full head, w0.5 | 1.09M | 3.53 | 32.59 | 0.047 | 13.6 | 65 | 553 |
| w1.0 + 30% magnitude pruning + 3-min fine-tune | 3.95M (30% zeros) | 5.33 | 34.02 | 0.030 | 15.9 | 59 | 585 |
| w1.0 + 50% magnitude pruning + 3-min fine-tune | 3.95M (50% zeros) | 5.33 | 33.59 | 0.032 | 15.9 | 59 | 580 |
| Student, **slim head**, w1.0 | 3.92M | 3.65 | 33.98 | 0.031 | 15.1 | 70 | 504 |
| Student, **slim head**, w0.75 | 2.27M | 2.62 | 33.46 | 0.037 | 13.0 | 74 | 487 |
| Student, **slim head**, w0.5 | 1.07M | 1.84 | 32.52 | 0.047 | 12.8 | 79 | 464 |

![pareto](results/figures/pareto.png)

**What the numbers show**
1. **Distillation repairs pruning.** Right after structured pruning (teacher weights copied, no training) the students
   score 30.25 / 26.54 / 25.95 dB. The distillation fine-tune brings them to 34.05 / 33.59 / 32.59 dB, recovering
   +3.8 / +7.0 / +6.6 dB.
2. **Our first students were smaller but not faster.** At 720p batch 1 they were only 1.05–1.23× the teacher's speed, and
   0.99–1.10× in batched throughput. A per-module FLOP count found the cause: our refinement + uncertainty head
   cost 1.98 GFLOPs, more than the 1.75 GFLOPs saved by removing two flow blocks. The first measurement is kept in
   `results/efficiency_run1.md`.
3. **The slim head turns compression into speed.** It runs at 1/4 resolution with 16 channels, costs 0.07–0.13 dB, and
   cuts compute to 36–72% of the teacher. Throughput rises to **1.18–1.33×** (batch 8), **1.11–1.30×** at batch 1, and
   **1.45–1.58×** on the CPU. It was added *after* the ablations and is reported as a separate variant.
4. **The speed-ups stay below the FLOP reduction** (e.g. 2.8× fewer FLOPs → 1.33× throughput). The unpruned
   encoder (0.7 GFLOPs), memory-bound warping, and per-layer GPU overhead do not shrink with width.
5. **Magnitude pruning gives no speed.** Zeros inside dense tensors do not speed up dense GPU kernels (latency
   unchanged), and 50% sparsity costs 0.46 dB. It would only help storage or sparse hardware. Both pruned models are
   dominated on the Pareto plot.
6. **FP16 is free accuracy-wise:** −0.03 dB in pure FP16 vs FP32, and 1.4–1.5× faster at 720p.
7. **Compression does not hurt uncertainty calibration.** Spearman ρ between predicted and actual per-frame error is 0.90–0.96
   for every compressed student (0.91 for the final model).
8. **Course targets met by every model:** at most 5.7M params (target ≤ 25M) and at most 17 ms per 720p frame (target ≤ 100 ms).

**Which model to deploy:** for the most accuracy, the final full-head w1.0, or the slim w1.0 (−0.07 dB, 18% more throughput).
For a speed budget, slim w0.75 is the best trade-off: 1.25× the teacher's throughput for −0.78 dB, still
7.6 dB above frame averaging. The full-head w0.5 is dominated by slim w0.5.

## Baselines and teacher on Vimeo-90K (source: `results/eval/summary.json`)

| Method | val PSNR | val SSIM | val LPIPS | test_id PSNR | test_id SSIM | test_id LPIPS |
|---|---|---|---|---|---|---|
| Duplicate frame | 23.05 | 0.716 | 0.068 | 22.79 | 0.715 | 0.070 |
| Average frames | 25.83 | 0.754 | 0.097 | 25.61 | 0.755 | 0.099 |
| RIFE v4.26 teacher (frozen) | 34.24 | 0.950 | 0.018 | 33.47 | 0.948 | 0.020 |

val n = 781 and test_id n = 3,782 (the full official test list). Evaluation uses FP16 autocast; an FP32 re-run of the teacher on
val gave the same 34.24 dB.

The teacher is about 2 dB below the ~35.6 dB that the RIFE paper reports on Vimeo. Our weights are Practical-RIFE v4.26,
a general-purpose release tuned for real-world video, not the benchmark model. We use it unchanged.

**Student target (fixed now, before any student training on Vimeo):**
- **Requirement:** at least 2 dB above the best non-learned baseline on Vimeo test_id, i.e. **≥ 27.61 dB** (average frames: 25.61).
- **Stretch:** width 1.0 within 1.0 dB of the teacher on val (≥ 33.24 dB). On DAVIS, the 500-iteration check was 0.35 dB below the teacher.
- The smaller widths (0.75 / 0.5) are judged on the accuracy-vs-latency Pareto plot in §7, not against a fixed bar.

## Ablations (source: `results/ablations.md`, `results/ablations_runs.csv`; Vimeo **val** only)
Width-1.0 student, 1,500 iterations each, seeds 0/1/2, with an identical budget. One factor changes per row.

**Why 1,500 iterations:** a 300-iteration schedule failed a ranking check decided in advance (Spearman ρ 0.00, 3 sign flips; `results/schedule_check.md`).

**Learning rate:** 5e-5 was also checked, with an adoption rule set in advance (more than +0.10 dB on val). It gained only +0.06 dB, so 2e-4 stays.

| Config | val PSNR (mean ± std) | val SSIM | val LPIPS | train min | Δ PSNR vs base | Beyond seed noise (> 2·SE)? |
|---|---|---|---|---|---|---|
| base (Charbonnier + census, distill, 256², full aug) | 33.77 ± 0.05 | 0.9514 | 0.0306 | 3.9 | – | – |
| L1 only (no census) | **33.90 ± 0.02** | 0.9517 | 0.0307 | 2.6 | **+0.13** | yes |
| no distillation (output + flow) | 33.63 ± 0.06 | 0.9501 | 0.0318 | 3.3 | −0.14 | yes |
| 128² crops | 33.76 ± 0.05 | 0.9512 | 0.0300 | 1.9 | −0.02 | no |
| no augmentation | 33.85 ± 0.18 | 0.9523 | 0.0302 | 4.0 | +0.08 | no |

![ablations](results/figures/ablations_psnr.png)

**Reading the table**
- **Distillation helps.** Removing it costs 0.14 dB, beyond seed noise, and LPIPS gets worse.
- **Plain L1 beats Charbonnier + census** by 0.13 dB and trains 35% faster. A likely reason: the student starts from the teacher, so the census term (which helps learn motion from scratch) adds little and may pull against the PSNR objective.
- **Crop size and augmentation are within seed noise.** The no-augmentation spread (±0.18) is as large as the effect. 128² crops train 2× faster at no measurable cost.
- **All differences are small (under 0.3 dB).** The student inherits the teacher's flow, so the design choices only fine-tune it. With n = 3 seeds, the noise test is coarse.
- **No config reaches the teacher** (34.24 dB on val).

**Final student config (chosen on val only):** L1 reconstruction, distillation on, 256² crops, full augmentation, 5,000 iterations.

## Uncertainty and the keep / flag / reject decision (source: `results/uncertainty/vimeo_val.json`, `results/uncertainty_tau.json`; **val**)
Per frame, u is the mean predicted Laplace scale b. For a Laplace distribution E|error| = b, so u is the model's own
estimate of its mean absolute error.

| Metric (Vimeo val, 781 frames, final student) | Value | Target |
|---|---|---|
| Spearman ρ(u, per-frame MAE) | **0.914** | ≥ 0.4 |
| Spearman ρ, 3-seed deep ensemble (std of 3 predictions) | 0.902 | – |
| Calibration: observed MAE / predicted MAE | 0.977 | 1.0 |
| AUSE, frame level (mean b / ensemble) | 0.00022 / 0.00025 | 0 = perfect |
| AUSE, pixel level | 0.0011 | – |
| PSNR of accepted frames when rejecting the 20% most uncertain | 35.31 vs 34.05 (**+1.26 dB**) | > 0 dB |

![uncertainty](results/figures/uncertainty_vimeo_val.png)

**Decision policy.** Both thresholds were chosen on val, then frozen:
- **insert** if u ≤ τ_flag = 0.01275 (80th percentile on val);
- **insert + flag for review** if u ≤ τ_reject = 0.02277 (99th percentile);
- **do not insert** above τ_reject (blend fallback + flag).

| On val | insert | flag | not inserted | PSNR inserted / flagged | Overall PSNR |
|---|---|---|---|---|---|
| fraction of frames | 80.0% | 19.0% | 1.0% | 35.31 / 29.17 dB | 33.99 dB |

**Why two thresholds and not "reject the uncertain 20%":** among those frames, the model still beats a blend 99.4% of
the time. Replacing them all with blends would drop overall PSNR from 34.05 to 32.64 dB. Uncertain frames go to a
human; only OOD-level uncertainty stops insertion.

**OOD check, scene cuts built from val pairs:** 85% are not inserted and 91% are flagged or not inserted.

## Robustness and OOD (source: `results/robustness_vimeo_val.json`, `results/figures/robustness_vimeo_val.png`; **val**, 300 triplets)
The corruption is applied to the two input frames; the ground truth stays clean. PSNR in dB.

| Condition | Student | Teacher | Averaging | Student u (clean = 0.0098) | Flagged | Not inserted |
|---|---|---|---|---|---|---|
| clean | 34.16 | 34.29 | 25.89 | 0.0098 | 19% | 1% |
| Gaussian blur σ = 1 / 2 / 3 | 30.87 / 27.55 / 25.72 | 31.13 / 27.61 / 25.74 | 25.88 / 25.20 / 24.44 | **0.0065 / 0.0047 / 0.0039** | 2 / 0 / 0% | 0% |
| low light γ = 1.5 / 2 / 3 | 19.09 / 15.10 / 12.04 | 19.15 / 15.14 / 12.07 | 18.16 / 14.73 / 11.90 | **0.0091 / 0.0081 / 0.0065** | 16 / 11 / 8% | 0% |
| JPEG q = 50 / 20 / 10 | 32.07 / 30.37 / 28.27 | 32.14 / 30.41 / 28.26 | 25.60 / 25.24 / 24.56 | 0.0119 / 0.0136 / 0.0156 | 37 / 51 / 63% | 4 / 5 / 13% |
| noise σ = 0.02 / 0.05 / 0.10 | **32.60 / 29.19 / 24.87** | 31.34 / 26.40 / 21.39 | 25.36 / 23.72 / 21.00 | 0.0132 / 0.0207 / 0.0330 | 44 / 100 / 100% | 3 / 26 / 98% |
| occlusion patch 1/8, 1/4, 1/3 of side | 31.72 / **28.00 / 25.86** | 33.33 / 32.70 / 31.85 | 25.39 / 24.42 / 23.60 | 0.0113 / 0.0206 / 0.0311 | 32 / 90 / 98% | 3 / 34 / 82% |
| brightness change I1 × 1.1 / 1.25 / 1.5 | 30.41 / 24.62 / 19.86 | 29.74 / 24.23 / 19.46 | 24.92 / 22.68 / 19.85 | 0.0130 / 0.0268 / 0.0562 | 47 / 88 / 100% | 6 / 58 / 97% |

| OOD probe | Mean u vs clean | Flagged | Not inserted | Note |
|---|---|---|---|---|
| scene cut (I0, I1 from different clips) | 8.1× | 72% | 64% | some pairs come from neighbouring clips of the same group, so not every "cut" is a real cut |
| two pure-noise frames | 10.1× | 100% | 100% | |
| two black frames | 0.07× | 0% | 0% | trivially easy, so correctly confident |
| text / HUD overlay on all frames | 1.0× | 19% | 0.3% | PSNR 33.32 overall, **37.35 inside the HUD box**: text is preserved |

**Findings**
- **Blind spot: blur and low light make the model *more* confident while PSNR collapses.** u measures how well the two
  inputs agree, not how degraded they are. The QC classifier is the safeguard for degraded inputs, so the two
  components complement each other.
- **The student is far more robust to noise than the teacher** (+2.8 dB at σ = 0.05, +3.5 dB at σ = 0.1).
  Distillation plus our augmentation likely make it smoother.
- **The student is far less robust to occlusion** (−4.7 dB at a quarter-size patch). With 3 instead of 5 flow blocks
  it has less capacity to reason around a missing region. It does flag 90% of those frames.
- **Motion:** Vimeo val has too little motion for a clear trend (Spearman ρ(motion, PSNR) = −0.09; the largest bin
  is only 11–24 px). The locked skip-frame set (33.5 px median) tests large motion in the final pass.
- **Shortcut check on the uncertainty map:** at pixel level, b correlates a little more with the image gradient
  (ρ 0.68) than with the true error (0.62), so the map is partly an edge detector. At frame level it ranks frames well
  (ρ 0.91), which is what the decision uses.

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
- **Vimeo-90K from a mirror.** The copy comes from a third-party Kaggle upload whose listed licence is "Unknown". It passed
  our integrity check against the official list sizes and image format, but we cannot prove it is byte-identical to the
  official zip. One deviation: its `tri_trainlist.txt` has **51,313** IDs, while the paper reports 51,312. All IDs
  are well-formed, unique and sorted, all their images exist at 448×256, and none is in the test list. We accepted the
  file and changed the expected count in `scripts/check_vimeo.py` (team decision, 2026-12-01). Training uses a
  15,000-triplet sample of this list, so the effect is negligible.
- **The student inherits the teacher.** "Student vs teacher" measures the cost of compression, not learning from zero.
- **Motion estimator.** Farnebäck saturated on large motion, so all motion statistics use RAFT (a separate pretrained model).
