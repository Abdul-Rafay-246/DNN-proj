# Results

Every number here is copied from a results file written by a script. The source file is named next to each table.
All development decisions used Vimeo **val** only. Test sets were evaluated **once**, by `scripts/final_eval.py`
at commit `aaf35ff` on 2026-12-02 (`results/final/DONE.json`; locked-set accesses are listed in
`results/final_eval_log.txt`).

## Verdict: **GO**, with two documented weaknesses

| Requirement (adapted for VFI) | Target | Achieved | Met? | Source |
|---|---|---|---|---|
| Student beats best non-learned baseline on test_id | ≥ +2 dB PSNR | **+7.79 dB** (33.40 vs 25.61, frame averaging) | ✅ | `results/eval/summary.json` |
| Gap to pretrained RIFE teacher on test_id | report | **−0.07 dB** (33.40 vs 33.47); SSIM +0.003, LPIPS +0.012 (worse) | – | same |
| PSNR drop on shifted set (SNU-FILM Hard+Extreme) | quantified, explained | **−6.24 dB** (33.40 → 27.16; Hard 29.63, Extreme 24.69). Teacher: −5.84 dB. Still +4.08 dB over averaging | ✅ | same |
| Model size | ≤ 25M params | **3.95M** (final); 1.07M (slim w0.5) | ✅ | `results/efficiency.md` |
| Inference at 720p on RTX 5060 (FP16) | ≤ 100 ms/frame | **15.8 ms** (final); 12.8 ms (slim w0.5) | ✅ | same |
| Uncertainty–error Spearman ρ (val / test_id) | ≥ 0.4 | **0.914 / 0.918** (SNU 0.70, DAVIS 0.77, skip 0.45) | ✅ | `results/uncertainty/*.json` |
| Accepted-set PSNR gain when rejecting the 20% most uncertain | > 0 dB | **+1.30 dB** on test_id (SNU +1.34, DAVIS +1.60, skip +0.74) | ✅ | same (risk–coverage at 80%) |
| QC macro recall on high-cost classes (in-dist) | ≥ 90% | **99.5%** (test_id) | ✅ | `results/qc/qc_results_final.json` |
| QC macro F1 on shifted corruptions | ≥ 75% | **73.4%** | ❌ (−1.6 points) | same |
| QC ECE after temperature scaling | ≤ 0.10 | **0.008** (test_id); 0.153 on the shifted set | ✅ (in-dist) | same |

**Why GO.** The verdict rule is: the student clearly beats the non-learned baselines, meets size and latency, and the
uncertainty is informative (ρ ≥ 0.4 and rejection improves accepted quality). All of those hold, on test_id and also on
all three locked shift sets:
- 4–4.6 dB above averaging on SNU-FILM and DAVIS, and 1.0 dB on the large-motion skip set;
- ρ 0.45–0.77 on the shifted sets;
- rejection helps everywhere.

The system also "knows when it is unsure" where it matters: under shift it automatically inserts fewer frames
without a flag:

| Set | PSNR | Inserted | Inserted + flagged | Not inserted | PSNR of inserted (unflagged) frames |
|---|---|---|---|---|---|
| Vimeo test_id | 33.40 | 75.7% | 21.9% | 2.4% | 34.94 |
| SNU-FILM Hard+Extreme | 27.16 | 50.8% | 32.1% | 17.1% | 30.20 |
| DAVIS test (12 clips) | 27.14 | 43.3% | 38.1% | 18.6% | 31.14 |
| Skip-frame (3× motion) | 20.13 | 15.4% | 27.8% | **56.8%** | 23.61 |

(`results/uncertainty/<set>.json`; thresholds frozen on val.) The less familiar the data, the more frames go to a human
or are refused. On the skip set 57% are refused, and SNU-FILM Extreme gets only 36% coverage against 66% for Hard.

**The two documented weaknesses**
1. **QC on unseen corruption types (macro-F1 73.4%, target 75%).**
   - Real H.264/H.265 codec artefacts are recognised as "compression" only **27%** of the time (training used JPEG).
     They are mostly called clean (17/60) or blur (16/60).
   - 9 of 60 clean SNU frames are called "glitch": the same domain-shift false positive the smoke test showed.
   - High-cost recall stays at **99.2%** under shift (frozen 98%, glitch 100%), so the classes that trigger auto-repair
     are still caught.
   - **Cheapest fix:** add real ffmpeg re-encodes and motion-blur kernels of *training* frames to the QC training
     synthesis (about 4 min per run).
2. **The compression cost concentrates in very large motion, and the uncertainty under-reports error under shift.**
   - On test_id the student is 0.07 dB from the teacher; on the shift sets 0.5–0.6 dB. On the fastest DAVIS clip (a
     camera tracking a motorbike, 100–130 px) the teacher is 4–8 dB better per frame: our pruned 1/8- and 1/2-scale
     flow blocks are what handle that range.
   - Observed error is 1.5–2× the predicted error on the shift sets (calibration ratio 1.51–1.97, against 1.02 on test_id).
   - The ranking stays good, so the decision still works.
   - **Cheapest fixes:** keep a 1/8-scale flow block in the student (small cost), and add a motion-magnitude
     reject rule.

## Final evaluation in detail (single `--final` run; source `results/eval/summary.json`)

| Method | Vimeo test_id | SNU-FILM Hard+Extreme | DAVIS test (12 clips) | Skip-frame (k = 3) |
|---|---|---|---|---|
| Duplicate frame | 22.79 | 20.72 | 20.31 | 17.35 |
| Frame averaging | 25.61 | 23.08 | 22.54 | 19.10 |
| RIFE v4.26 teacher (frozen) | 33.47 | 27.63 | 27.78 | 20.63 |
| **Final student** (full head, w1.0) | **33.40** | **27.16** | **27.14** | **20.13** |
| Slim w0.75 (deployment candidate for speed) | 32.85 | 26.72 | 26.61 | 19.85 |
| SSIM: student / teacher | 0.951 / 0.948 | 0.835 / 0.843 | 0.804 / 0.819 | 0.584 / 0.605 |
| LPIPS: student / teacher (lower is better) | 0.031 / 0.020 | 0.086 / 0.067 | 0.091 / 0.063 | 0.220 / 0.173 |

**SNU-FILM by difficulty:**

| Method | Hard | Extreme |
|---|---|---|
| Student | 29.63 | 24.69 |
| Teacher | 30.10 | 25.15 |
| Averaging | 24.51 | 21.64 |

**test_id, all efficiency variants:**

| Variant | test_id PSNR |
|---|---|
| Student w0.75 | 32.98 |
| Student w0.5 | 32.08 |
| Slim w1.0 | 33.33 |
| Slim w0.75 | 32.85 |
| Slim w0.5 | 31.99 |

The ranking is identical to val, and val → test_id drops of 0.5–0.7 dB are uniform, so there is no sign of overfitting
to val.

**DAVIS dev78 (context only; these clips were used during development):** student 26.37 (train clips) and 27.42 (val
clips). That is in line with DAVIS test (27.14), so development on those clips did not inflate the DAVIS result.

**Uncertainty on the test sets** (`results/uncertainty/*.json`):

| Set | ρ(u, MAE) | ρ ensemble | AUSE (frame) | Observed / predicted MAE |
|---|---|---|---|---|
| Vimeo val | 0.914 | 0.902 | 0.00022 | 0.98 |
| Vimeo test_id | 0.918 | 0.889 | 0.00024 | 1.02 |
| SNU-FILM | 0.701 | 0.621 | 0.0039 | 1.59 |
| DAVIS test | 0.772 | 0.755 | 0.0024 | 1.51 |
| Skip-frame | 0.447 | **0.742** | 0.0149 | 1.97 |

On the skip set the 3-seed ensemble is a much better error predictor than the head (0.74 vs 0.45). At extreme motion the
single model is confidently wrong, but different seeds are wrong in different ways.

**Robustness on test_id** (`results/robustness_vimeo_test.json`, 300 triplets) reproduces every val finding:
- student vs teacher under noise σ = 0.05: 29.07 vs 26.37;
- occlusion 1/4: 27.75 vs 32.07;
- blur and low light lower the uncertainty;
- 90% of scene cuts are refused (94% flagged or refused);
- HUD text is kept at 37.85 dB inside the text box.

**Shortcut check on test sets** (`results/explain/*.json`): student minus averaging on moving pixels is +8.53 dB
(test_id), +4.37 (SNU), +4.83 (DAVIS) and +1.02 (skip). The model does real motion compensation; its advantage shrinks
as motion grows. Failure cases: `results/failure_cases/README.md`.

**QC classifier final** (`results/qc/qc_results_final.json`, `results/figures/qc_calibration_final.png`):

| Set | accuracy | macro-F1 | high-cost recall | ECE before / after T | recall clean / frozen / blur / compression / glitch |
|---|---|---|---|---|---|
| val | 0.990 | 0.990 | 0.990 | 0.006 / 0.007 | 0.97 / 1.00 / 1.00 / 1.00 / 0.98 |
| test_id (Vimeo test frames) | 0.985 | 0.985 | **0.995** | 0.007 / 0.008 | 0.94 / 1.00 / 1.00 / 1.00 / 0.99 |
| **shift** (SNU-FILM content, motion blur, real H.264/H.265) | 0.763 | **0.734** | **0.992** | 0.145 / 0.153 | 0.73 / 0.98 / 0.83 / **0.27** / 1.00 |

With the val-chosen review threshold, 86.7% of shifted frames are decided automatically, at 81.9% accuracy. The rest go
to review.

## GPU time, what was scaled down, and what to run longer
- **GPU time used: about 5 h in total.**
  - About 55 min in the DAVIS era: environment, probes, the student-collapse diagnosis.
  - About 2 h 45 min of Vimeo-era training runs (from the run logs). This includes 22 min lost to the bf16 QC crashes.
  - About 1 h 15 min of evaluation: baselines, motion analysis, the schedule check, efficiency (twice), uncertainty and
    robustness (twice), explainability, and the final evaluation (27 min).
- **Over budget, and why.** That is above the 2–3 h guideline: the team allowed extra time where it improved
  results. That went to 3 QC seeds per loss, width students on the full schedule, the slim-head variant and the
  learning-rate check.
- **Scaled down:**
  - 15,000 of 51,313 Vimeo train triplets;
  - 1,500-iteration ablations (300 failed the ranking check);
  - a 5,000-iteration final student (instead of 8,000);
  - 3-minute pruning fine-tunes;
  - 300-triplet subsets for robustness and explainability.
- **With more time (e.g. Colab/Kaggle), in order of expected value:**
  1. Train the student on all 51k triplets plus large-motion data (Vimeo septuplet, X4K1000FPS) for 50–100k iterations,
     keeping a 1/8-scale flow block. That targets the large-motion gap to the teacher.
  2. Retrain the QC classifier with real codec re-encodes and motion blur in training.
  3. Base the decision on a high percentile of b plus a motion-magnitude / flow-consistency rule. That fixes both
     policy misses seen in the failure cases.
  4. Add an LPIPS loss term to close the perceptual gap (LPIPS 0.031 vs 0.020).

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

![motion](../results/figures/motion_hist.png)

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

![pareto](../results/figures/pareto.png)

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

![ablations](../results/figures/ablations_psnr.png)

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

![uncertainty](../results/figures/uncertainty_vimeo_val.png)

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

**Threshold sensitivity** (source: `results/uncertainty/threshold_sensitivity.json`; τ_flag taken at other val
percentiles, then applied to the per-frame results of each set). "Unflagged" is the share of frames with u ≤ τ_flag;
"gain" is the PSNR of the unflagged frames minus the PSNR of all frames.

| τ_flag (val percentile) | τ_flag | Vimeo test: unflagged / gain | SNU: unflagged / gain | DAVIS: unflagged / gain | Skip: unflagged / gain |
|---|---|---|---|---|---|
| 60th | 0.0100 | 56.5% / +2.69 dB | 32.6% / +4.65 dB | 23.4% / +5.79 dB | 8.2% / +2.98 dB |
| 70th | 0.0112 | 66.2% / +2.11 dB | 39.7% / +3.91 dB | 34.1% / +4.74 dB | 12.7% / +3.24 dB |
| **80th (deployed)** | **0.0127** | **75.7% / +1.55 dB** | **50.8% / +3.04 dB** | **43.3% / +4.00 dB** | **15.4% / +3.48 dB** |
| 90th | 0.0155 | 86.4% / +0.90 dB | 63.9% / +2.27 dB | 56.9% / +3.24 dB | 22.6% / +2.84 dB |
| 95th | 0.0177 | 92.1% / +0.54 dB | 71.1% / +1.84 dB | 65.6% / +2.46 dB | 29.4% / +2.78 dB |

The trade-off is smooth, so the 80th percentile is a **reviewer-workload setting** (about one in-distribution frame in
five is flagged), not a fragile optimum. τ_reject (99th percentile) only removes the extreme tail, where scene cuts and
broken inputs lie.

**OOD check, scene cuts built from val pairs:** 85% are not inserted and 91% are flagged or not inserted.

## Video-level check and end-to-end speed (source: `results/temporal_eval.json`, `scripts/temporal_eval.py`)
Triplet scores ignore flicker between consecutive generated frames, so whole clips were converted too. Set: the 8 DAVIS
**development** clips in `data/processed/val` (854×480; not a locked set). Every odd frame is dropped and regenerated
from its two even neighbours (276 generated frames), so each one has a ground truth.

**Temporal error** TE = mean |(O_t − O_{t−1}) − (G_t − G_{t−1})| over all consecutive output frames, in gray levels
(0–255). It is 0 when the output video changes over time exactly as the real video does; flicker, judder and frozen
motion all raise it.

| Method | PSNR of generated frames | TE ↓ |
|---|---|---|
| Duplicate | 20.24 dB | 14.60 |
| Frame averaging | 22.40 dB | 12.19 |
| RIFE v4.26 teacher | 27.74 dB | 6.33 |
| **Student F1.0 (every frame inserted)** | **27.34 dB** | **6.89** |
| Student F1.0 + deployed policy (rejected → duplicate) | 26.38 dB | 8.62 |

These pairs span a 2-frame gap (large motion), so the policy decided insert 114 / flag 83 / do not insert 79 (29%).
Replacing a refused frame with a duplicate **raises** temporal error from 6.89 to 8.62: refusal trades a doubtful frame
for visible judder. This supports flagging uncertain frames for review rather than refusing them.

**End-to-end speed** of the deployed `System.process` (QC, repair, 2× generation and decisions; FP16 on the RTX 5060
Laptop GPU; after a warm-up clip; frames already in memory, so decoding is excluded):

| Measure | Value |
|---|---|
| Input / output frames | 284 / 560 (854×480) |
| Processing time per input frame | **21.0 ms** |
| Output frames per second, processing only | 94 |
| Output frames per second, including H.264 encoding | 53 |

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

## Bad-frame QC classifier (source: `results/qc/qc_results_val.json`, `results/qc/calibration.json`; **val**)
MobileNetV3-Small (ImageNet weights) with a 6-channel input (current frame and |current − previous|), 224×224 crops at
native resolution. Five classes are synthesised from real consecutive Vimeo frames. 1,500 iterations × batch 64, FP32.
Val is a fixed set of 1,000 samples (200 per class).

| Loss (seeds 0/1/2) | val accuracy | val macro-F1 | High-cost recall (frozen, glitch) | val NLL |
|---|---|---|---|---|
| **Class-weighted CE** (high-cost ×2), chosen | 0.993 ± 0.002 | **0.993 ± 0.002** | 0.993 ± 0.002 | 0.029 |
| Focal loss (γ = 2, same weights) | 0.990 ± 0.001 | 0.990 ± 0.001 | 0.991 ± 0.001 | 0.086 |

The difference is small (0.3 points, about 1.5× the seed std). **CE was chosen on val macro-F1**, and its seed-0 model
is the final QC model, so we did not pick the luckiest seed. Focal loss gives a clearly worse NLL: it spreads probability
away from the predicted class, so it is less confident and less well calibrated here.

| Final QC model on val | Value | Target |
|---|---|---|
| Per-class recall: clean / frozen / blur / compression / glitch | 0.97 / 1.00 / 1.00 / 1.00 / 0.98 | – |
| Macro recall on high-cost classes | **0.99** | ≥ 0.90 |
| ECE before / after temperature scaling (T = 0.92, fitted on val NLL) | 0.0057 / 0.0067 | ≤ 0.10 |
| Review threshold (lowest confidence whose accepted frames reach 99.5% on val) | confidence ≥ 0.664 | – |
| Coverage / accuracy of accepted frames | 99.2% / 99.6% | – |

- **ECE is tiny with or without T.** Fitting T to the NLL slightly *raises* ECE (0.0057 → 0.0067): the two calibration
  measures disagree at this level, and both are about 15× below the target.
- **Training stability:** bf16 autocast crashed natively in 3 of 7 runs (an abort inside the backward pass, most likely the
  bf16 depthwise-conv backward on sm_120). All QC runs were re-trained in FP32; the bf16 runs are archived in
  `results/archive_qc_bf16/`.
- **Smoke test on a development DAVIS clip, with a frozen and a glitched frame inserted:**
  - Both defects were detected and repaired.
  - 2 clean DAVIS frames were also labelled "glitch" (confidence 0.89–0.97): a domain-shift false positive.
  - Because repairs span a 2-frame gap, their uncertainty is high and the pipeline flags them, so none were
    changed silently.
  - The shift test in the final pass measures this properly.

![qc](../results/figures/qc_calibration.png)

**Grad-CAM** (`results/figures/qc_gradcam.png`, 3 val examples per class)
- **Corruption-specific attention:** block-corruption and tearing glitches light up exactly the corrupted blocks and
  bands. Blur and compression get broad attention over textured and edge regions, where those artefacts are visible.
- **Frozen:** attention is diffuse, as expected. The evidence (|cur − prev| ≈ 0) is spread over the whole frame.
- **Shortcut found:** for the *channel-shift* glitch, attention sits on the **right image border**. Our synthesis uses
  `np.roll`, which wraps the shifted colour channel around the edge and leaves a coloured strip that real glitches
  do not have. The classifier learned that synthesis artefact. Fix: shift with edge padding (no wrap-around) and
  apply the glitch away from the borders. Recorded as a limitation; not changed after seeing it.

![gradcam](../results/figures/qc_gradcam.png)

## Baselines and teacher on DAVIS (development era; source `results/eval/summary.json`)
These DAVIS test_id numbers were computed **before** DAVIS test_id was locked. They are kept for transparency. The single
`--final` evaluation reproduced the baselines and teacher exactly (20.31 / 22.54 / 27.78) and gives the final student 27.14
(see the verdict section at the top).

| Method | DAVIS val PSNR | DAVIS test_id PSNR | test_id SSIM | test_id LPIPS |
|---|---|---|---|---|
| Duplicate frame | 20.26 | 20.31 | 0.575 | 0.163 |
| Average frames | 22.43 | 22.54 | 0.613 | 0.185 |
| RIFE v4.26 teacher | 27.72 | 27.78 | 0.819 | 0.063 |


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
- **One seed for the final models.** Ablations used 3 seeds. The final student, the width students and the slim-head
  students are single runs (seed 0); their differences of about 0.1 dB are within the ablation seed noise (std 0.02–0.18).
- **The slim head was added after the ablations,** in response to the first efficiency measurement. It is reported as a
  separate variant; the final (full-head) model was not changed after seeing test numbers.
- **The uncertainty under-reports error under shift:** observed error is 1.5–2× the predicted error on the shifted
  sets. The ranking (ρ) is what the decision uses and stays informative, but the absolute b values should not be read
  as calibrated error bars outside the training distribution.
- **Decision-policy blind spots** (failure cases): small severe regions are diluted by the frame mean, a global
  misalignment is invisible to the per-pixel b, and blur and low light lower u. Fixes are listed in
  `results/failure_cases/README.md`. None was applied after the test evaluation.
- **QC data are synthetic.** The test shift (real codecs, motion blur) shows the gap (macro-F1 73.4%). Grad-CAM shows
  one synthesis shortcut: the channel-shift glitch wraps around the image border via `np.roll`.
- **The duplicate fallback causes judder.** On whole clips with large motion, refused frames replaced by duplicates
  raise the temporal error (6.89 → 8.62, `results/temporal_eval.json`). The fallback protects against presenting a
  doubtful frame as real, not against visible artefacts.
- **Perceptual quality.** The student's LPIPS is consistently worse than the teacher's (0.031 vs 0.020 on test_id); the L1
  objective favours slightly soft outputs.
- **The DAVIS test result matches the DAVIS-era check.** The final Vimeo-trained student scores 27.14 on DAVIS test; the
  DAVIS-trained 500-iteration check had scored 27.16 before locking. The numbers agree; neither was used for a choice.
