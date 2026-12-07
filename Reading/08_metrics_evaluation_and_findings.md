# 8. What was measured and what the findings mean

[Reading index](README.md) · Previous: [Comparisons and seeds](07_baselines_ablations_and_seeds.md) · Next: [Explainability](09_explainability_and_failure_analysis.md)

## 8.1 Reconstruction metrics

**MAE** is mean absolute RGB error in normalized `[0,1]` values. It is useful because the predicted scale b is trained against this kind of error. **MSE** squares RGB differences before averaging, so larger mistakes contribute disproportionately.

**PSNR**, in decibels, is `10 log10(1/MSE)` for normalized images. Higher is better. The code clamps MSE below at 1e−10, making a perfect match score 100 dB by convention. It computes PSNR per image and averages those dB values. That is not equal to converting the pooled MSE to dB. A numerical improvement need not be visibly obvious for every image.

**SSIM** compares local luminance, contrast, and structure. The implementation uses an 11×11 Gaussian window, sigma 1.5, constants `0.01²` and `0.03²`, valid convolution, and averaging across RGB channels and spatial positions. Higher is better.

**LPIPS** measures a learned feature-space difference using a frozen AlexNet-based network on inputs transformed to `[-1,1]`. Lower is better. It is an additional perceptual proxy, not a complete model of human preference. LPIPS is present in archived evaluation; the fresh CPU follow-up did not run a new LPIPS pass.

Implementation: [metrics.py](../src/metrics.py). Do not compare values across differing crop, resize, color, quantization, or precision conventions as if they were the same experiment.

## 8.2 Classification and review metrics

For a class, precision is correct predictions divided by all predictions of that class; recall is correct predictions divided by all true members. F1 is their harmonic mean. **Macro-F1** averages F1 across all five classes so each class contributes equally. **High-cost recall** averages frozen and glitch recall.

The confusion matrix has true classes in rows and predicted classes in columns. Its diagonal shows correct decisions; a clean→glitch error can lead to an unnecessary repair proposal even when overall F1 is high.

**NLL** penalizes low probability on the true class. **ECE**, expected calibration error, groups confidence into 15 equal-width bins and weights each bin's absolute confidence-versus-accuracy gap by its sample fraction. Lower is better. ECE depends on binning and sample size; temperature fitted for NLL need not improve ECE.

**Coverage** is the fraction passing the confidence threshold. **Accepted accuracy** measures correctness conditional on passing. For review, less coverage implies more deferred cases. These classification deferrals should not be confused with VFI's flag/reject counts or with the count of changed source pixels.

## 8.3 Error-scale quality is a separate measurement

**Spearman correlation** measures rank association: do higher predicted scales occur on more erroneous predictions? It does not verify the scale's absolute units. **Observed/predicted MAE ratio** compares their means; a value near one supports average scale agreement. A ratio near two means the observed error is about twice the predicted scale on average.

**Sparsification** removes the highest-risk pixels or frames and measures error on what remains. An oracle removes the truly highest-error elements. **AUSE**, area under the sparsification-error gap, integrates the difference between model and oracle curves. Here removal fractions run from 0 to 0.95 in 20 steps; pixel analysis subsamples at stride 2. Lower AUSE is better ranking under that definition.

These diagnostics support reviewing difficult cases. They do not establish that duplicate or average is a better replacement. The emitted fallback must be scored directly against its target.

## 8.4 Fair CPU comparison protocol

The completed run uses **all 3,782 official Vimeo test triplets**, **11 methods**, **41,602 quality records**, native **448×256**, **FP32**, an **i3-1315U**, **four PyTorch threads**, and one OpenCV thread. Quality images are RGB uint8, including rounded neural outputs and actual policy fallbacks.

The quality pass shares a frozen prediction between wrappers that need the same model output. This saves experimental work; it is not a deployment speedup. Latency is measured separately with independent uncached execution.

Timing selects the same 100 cases for every method with NumPy seed 123, uses two warm-ups per method/resolution, then three repeats per case/method. The table averages the per-case median times. Method ordering is shuffled with a fixed case-dependent seed. All 1,100 timed case/method outputs match the quality-pass prediction hashes.

Timing includes the method's conversion/routing/model/output work from RGB inputs to emitted RGB output. It excludes model loading, disk I/O, video decoding/encoding, QC, source repair, and metric computation. The full experiment's recorded elapsed time is **1,675.6 seconds, 27.93 minutes**, including its quality/timing/diagnostic workflow after initialization. That number is not GPU training time or video-conversion time.

Evidence: [test summary](../results/course_cpu/vimeo_test_frozen/TEST_RESULTS.md), [manifest](../results/course_cpu/vimeo_test_frozen/manifest.json), [per-pair CSV](../results/course_cpu/vimeo_test_frozen/per_pair.csv), and [timings](../results/course_cpu/vimeo_test_frozen/timings.csv).

## 8.5 Complete fresh natural-test results

| Method | PSNR ↑, dB | SSIM ↑ | CPU midpoint ms ↓ | Neural calls/pair |
|---|---:|---:|---:|---:|
| Duplicate | 22.7894 | 0.71491 | 0.02 | 0 |
| Average | 25.6068 | 0.75449 | 0.39 | 0 |
| Farnebäck | 32.1137 | 0.92984 | 44.25 | 0 |
| Raw full | 33.3771 | 0.95038 | 83.26 | 1 |
| Raw slim | 32.8314 | 0.94428 | 62.11 | 1 |
| Existing risk policy | 33.1643 | 0.93892 | 82.11 | 1 |
| Adaptive | 33.1643 | 0.93892 | 85.71 | 1 |
| No static gate | 33.1643 | 0.93892 | 85.30 | 1 |
| Global-only static gate | 33.1639 | 0.93892 | 85.16 | 0.9997 |
| No cut guard | 33.1643 | 0.93892 | 85.41 | 1 |
| No risk rejection | 33.3771 | 0.95038 | 84.72 | 1 |

![Quality and CPU cost on the frozen test comparison](../results/report_figures/vimeo_test_complete/routing_quality_latency.png)

The full student has the strongest mean reconstruction in this menu. Slim reduces measured latency by **25.4%**, losing **0.5457 dB**. Farnebäck reduces latency by **46.8%**, losing **1.2634 dB** versus full. These are measured tradeoffs, not accuracy improvements over full.

The adaptive candidate and existing policy emit identical images on all 3,782 cases. All adaptive routes are neural; it saves **zero calls** and adds **4.4% latency**. The tiny timing differences between wrappers doing equivalent neural work are not evidence of model efficiency. The global-only ablation shortcuts one localized-motion case and slightly worsens quality, illustrating the motivation for spatial protection without establishing an overall adaptive benefit.

## 8.6 Why good risk ranking did not make rejection useful

Raw full scale versus raw MAE has Pearson correlation **0.904** and Spearman **0.918**. The existing policy nevertheless rejects **91** cases for duplicate fallback, and **all 91** have worse reconstruction than the raw prediction. The mean policy loss is **0.2128 dB**.

Decision counts are **2,869 insert**, **822 flag**, and **91 reject**. Flags still emit the neural image. A hard neural example can still be much easier than the same example with no motion reconstruction at all.

![Error ranking and the actual PSNR impact of duplicate rejection](../docs/report_assets/rejection.png)

This result motivates separating review from destructive fallback selection. It does not itself validate a new fallback; that would require a new validation-selected policy and a separate held-out evaluation.

## 8.7 Paired comparisons and source-group intervals

All methods see the same cases, so compare their per-case differences. A **bootstrap interval** repeatedly resamples evaluation units, recomputes a statistic, and describes its sampling variation. Here the unit is the source group, preserving correlated triplets within each group.

The saved analysis uses **2,000 resamples of 78 groups**, NumPy seed 0. Group resampling is more appropriate than pretending all triplets are independent, but it does not remove training/test source overlap or create new training runs.

| Candidate minus raw full, except where stated | Mean PSNR delta | 95% group-bootstrap interval |
|---|---:|---|
| Farnebäck | −1.2634 dB | [−1.3175, −1.2136] |
| Slim | −0.5457 dB | [−0.5709, −0.5233] |
| Existing policy | −0.2128 dB | [−0.2682, −0.1614] |
| Adaptive minus existing policy | 0 | [0,0] |

These describe source-group sampling variation for frozen checkpoints. They are not uncertainty over retraining, confidence guarantees for individual frames, or evidence of performance on a new camera domain.

## 8.8 Archived GPU efficiency and shift evidence

Archived GPU timings use an RTX 5060 Laptop GPU, batch one, 720p FP16, 20 warm-ups and 100 synchronized timing repetitions. GFLOPs use 448×256 instead. Do not put the GPU and CPU milliseconds into one unlabeled comparison.

At width 1.0, changing full head to slim changes archived validation PSNR **34.047→33.983** and 720p GPU latency **15.84→15.07 ms**. This matched-width result isolates the head more closely than the CPU full-1 versus slim-0.75 comparison.

The full student's 3.945M parameters are fewer than the teacher's 5.665M, but its estimated **5.33 GFLOPs** exceed the teacher's **5.10** because of the expensive refinement head. Slim width 0.75 has about **2.62 GFLOPs**. Magnitude-zeroing keeps dense compute and produces no measured speed improvement. See [efficiency.json](../results/efficiency.json).

| Archived set | Student PSNR | Teacher PSNR | Student SSIM | Student LPIPS |
|---|---:|---:|---:|---:|
| Vimeo ID | 33.40 | 33.47 | 0.951 | 0.031 |
| SNU Hard/Extreme | 27.16 | 27.63 | 0.835 | 0.086 |
| DAVIS | 27.14 | 27.78 | 0.804 | 0.091 |
| DAVIS skip k=3 | 20.13 | 20.63 | 0.584 | 0.220 |

Quality falls on harder content and wider temporal separation. Archived observed/predicted scale ratios rise from about **1.02 on Vimeo ID** to **1.59 SNU**, **1.51 DAVIS**, and **1.97 skip**, so rank usefulness does not prevent shifted-domain underestimation. DAVIS prior exposure and reused scenes limit the interpretation.

## 8.9 QC and source-preservation findings

| QC evaluation | Macro-F1 | High-cost recall | ECE after T | Coverage | Accepted accuracy |
|---|---:|---:|---:|---:|---:|
| Validation | 0.9900 | 0.9900 | 0.0067 | 0.9920 | 0.9960 |
| ID test | 0.9849 | 0.9950 | 0.0082 | 0.9960 | 0.9869 |
| SNU/corruption shift | 0.7342 | 0.9917 | 0.1530 | 0.8667 | 0.8192 |

High-cost recall remains strong while shifted compression recall falls to **0.2667**. Confidence among accepted shift predictions is much less reliable than the validation target suggests. The balanced synthetic class mix also differs from an application where most frames may be clean. See [QC final results](../results/qc/qc_results_final.json).

![Synthetic source-preservation and correction tradeoff](../results/report_figures/vimeo_test_complete/repair_preservation_tradeoff.png)

On three held-out synthetic repair clips, original→guarded harmful clean edits fall **3/63→0/63**, while improved defects fall **6/9→3/9**. That supports conservative editing for these fixtures, with a clear correction cost. It is separate from the 3,782-triplet midpoint benchmark and must remain labeled synthetic.

## 8.10 How to choose figures for a report or presentation

All 26 existing PNG/PDF pairs are in [vimeo_test_complete/](../results/report_figures/vimeo_test_complete/), with [captions](../results/report_figures/vimeo_test_complete/CAPTIONS.md) and a [figure manifest](../results/report_figures/vimeo_test_complete/figure_manifest.json). Their scopes are mixed deliberately: 13 fresh midpoint analyses, five fixed-index qualitative comparisons, and eight archived/context panels.

Use quality/cost and paired distributions to explain baselines; training ablations for seed evidence; route/decision counts for policy behavior; rejection impact for the fallback finding; preservation plots for the synthetic guard tradeoff; QC shift plots for confidence limitations; and flow/CAM panels for diagnostic explanations. The five worst adaptive panels are selected failures, not a random sample. Fixed qualitative examples use indices 0,945,1890,2835,3781 and are documented separately.

The defensible conclusion is a system-level study of **when to spend computation, edit, or review**, with a compressed quality/cost option and explicit negative findings. It is stronger to report an unsuccessful speed hypothesis clearly than to describe synthetic shortcut savings as a demonstrated natural-video speedup.
