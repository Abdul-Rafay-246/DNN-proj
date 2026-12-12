# Report figure captions

Use the PDF figures in LaTeX and PNGs in slides.

## routing_quality_latency

All supplied natural triplets included; actual emitted fallbacks are scored. Quality covers 3782 pairs; uncached latency covers 100 fixed sampled pairs. Policy prediction reuse is excluded from latency. Error bars are sample SD across content/sampling-seed means, not training uncertainty. Latency uses each pair's median timing repeat.

## routing_pareto

All supplied natural triplets included; actual emitted fallbacks are scored. Quality covers 3782 pairs; uncached latency covers 100 fixed sampled pairs. Policy prediction reuse is excluded from latency. The key lists every operating point without overlapping labels. Dominance is computed on point means.

## condition_psnr

All conditions included, averaged over content/sampling seeds. Perfect static matches can inflate PSNR; cut ground truth is a declared left-hold convention.

## condition_latency

All conditions included, averaged over content/sampling seeds. Perfect static matches can inflate PSNR; cut ground truth is a declared left-hold convention.

## condition_neural_calls

All conditions included, averaged over content/sampling seeds. Perfect static matches can inflate PSNR; cut ground truth is a declared left-hold convention.

## condition_psnr_gain_over_existing_policy

Paired per-condition PSNR differences relative to student_policy. Positive values favour the row method; zero identifies equal quality. Static/cut conventions are excluded.

## routing_routes

Observed frequencies on the supplied dataset. Routes concern midpoint generation, excluding QC-requested repair calls.

## routing_decisions

Observed frequencies on the supplied dataset. Routes concern midpoint generation, excluding QC-requested repair calls.

## routing_example_distributions

Empirical cumulative distributions, not confidence intervals. Higher PSNR/SSIM is preferable; lower latency is preferable. Quality uses all examples; latency uses only measured uncached pairs. Overlapping lines can represent identical emitted outputs. Timing repeats are summarized by their pair median.

## routing_paired_quality

Every dot compares the same triplet, joined by case identity. Above the diagonal favours the vertical-axis method. Win/tie/loss uses 1e-6 dB tolerance; counts are descriptive, not independent training trials or a significance test. Dense point clouds are rasterized within the PDF to keep file sizes manageable.

## routing_uncertainty_error

Diagnostic association between mean Laplace scale and actual raw-student MAE (RGB in [0,1]). The right panel averages within quantile bins, with counts in CSV. This is a scale-versus-error diagnostic, not classification ECE, a probability guarantee, or a fitted test-set calibration. No thresholds are changed.

## routing_frozen_rejection_impact

Comparison within the existing policy's frozen insert/flag/reject groups. A flag still emits the neural midpoint; rejection emits the preceding endpoint. Raw and emitted scores use exactly the same cases within each group. This diagnoses the chosen rejection policy and does not retune it on test results. QC-requested input repairs are outside this comparison.

## routing_source_group_bootstrap

Dots are pair-weighted mean differences. Bars are percentile 95% intervals from 2,000 resamples of whole source-video groups with replacement, fixed random seed 0. Each sampled group keeps all its evaluated triplets. These intervals describe test-group sampling variation, not training-seed variation, calibrated prediction uncertainty, or new-domain generalization. Fewer than two groups gives no interval. No model or policy settings are selected from these diagnostics.

## repair_preservation_tradeoff

Previously saved synthetic repair fixtures, separate from natural midpoint evaluation. Frame counts are pooled across supplied clips, with explicit denominators. Undefined recall/precision is left undefined. Known-defect edit precision does not establish that an edit improves the defect.

## repair_quality_review_runtime

Each point is one supplied fixture, not a timing repetition. Reference videos are independently encoded. Runtime excludes loading, decoding, encoding and metrics. Larger review workload and changed quality must be considered alongside source preservation.

## training_ablations

Independent training seeds; fixed 1500 iterations. Dots show runs; diamonds and bars show mean and sample SD. Higher PSNR/SSIM and lower LPIPS are preferred. Source provenance is explicit; these are not newly executed training runs.

## training_validation_progress

Thin lines are individual training seeds; thick lines are means at recorded checkpoints. Fixed-subset checkpoint scores differ from final full-validation scores. No unrecorded training-loss curve is invented.

## natural_baselines

Saved raw-prediction comparisons on vimeo_test only, using the shared metric implementation. LPIPS is lower-better. This is separate from frozen-policy emitted-output scoring. Full dataset evaluation seconds are not per-frame latency.

## qc_confusion

Previously saved QC results: counts and row-normalized recall by true defect class. Shifted footage/corruptions are separate from ID and validation. These are not newly rerun QC tests.

## qc_shift_calibration

Saved QC metrics after temperature scaling. ECE is lower-better; macro-F1/recall are higher-better. The dashed targets are project requirements, not inferred confidence intervals. ECE summaries cannot reconstruct a reliability curve; use the original qc_calibration*.png outputs for reliability bins.

## model_efficiency

Saved GPU efficiency study, separate from CPU routing. Quality uses validation FP16 autocast; latency uses pure FP16 at 720p. Read the original study for that precision distinction. Single model variants have no invented seed error bars.

## Interpretation and provenance

- All supplied natural triplets included; actual emitted fallbacks are scored. Quality covers 3782 pairs; uncached latency covers 100 fixed sampled pairs. Policy prediction reuse is excluded from latency.
- One ordering seed was used: no across-seed error bars or training-variance claims apply to this routing run.
- Routing source: /media/sel68/New_Volume/GitHub/DNN-proj/results/course_cpu/vimeo_test_frozen; cpu; threads=4; split=vimeo_test; cached native resolution; original timer scope: RGB uint8 inputs -> emitted RGB uint8 midpoint; routing, transfers and model included; loading/I-O/metrics excluded. Synthetic content seeds and repeats are not training runs.
- Repair rates pool raw per-input records; repeated copies of the same input are rejected. Timings in repair_per_clip.csv include QC/repair/all midpoint generation, unlike routing-only timing.
- Training records explicitly supplied from /media/sel68/New_Volume/GitHub/DNN-proj/results/runs; counts per config: {'abl_crop128': 3, 'abl_loss_l1': 3, 'abl_no_aug': 3, 'abl_no_distill': 3, 'base': 3}. Inspect run_info.json to identify original hardware/dates. Missing seeds are not inferred.

## Additional fixed-index qualitative comparisons

### qualitative_test_idx0000

Test cache index 0, ID 00001/0389, chosen by fixed evenly spaced index rather than score. Top: endpoint inputs and real middle-frame target. Middle: average, Farneback, full raw student, slim raw student and frozen adaptive emitted output. Bottom: mean absolute RGB errors normalized to [0,1], using the same display range [0,0.10] for all methods, with higher values clipped in colour only. Titles use scores from the main test run. Display predictions were regenerated with the same frozen weights/configuration and checked against saved quality scores with tolerances of 0.001 dB PSNR, 1e-5 SSIM and 1e-6 MAE. Byte hashes and metric deltas are recorded in qualitative_checks.json; very small cross-process FP32 differences can change quantized pixel hashes without materially changing the displayed quality. These additional display passes are excluded from the recorded latency measurements. A fixed-index illustration is not a random sample or a failure-only selection.

### qualitative_test_idx0945

Test cache index 945, ID 00018/0790, chosen by fixed evenly spaced index rather than score. Top: endpoint inputs and real middle-frame target. Middle: average, Farneback, full raw student, slim raw student and frozen adaptive emitted output. Bottom: mean absolute RGB errors normalized to [0,1], using the same display range [0,0.10] for all methods, with higher values clipped in colour only. Titles use scores from the main test run. Display predictions were regenerated with the same frozen weights/configuration and checked against saved quality scores with tolerances of 0.001 dB PSNR, 1e-5 SSIM and 1e-6 MAE. Byte hashes and metric deltas are recorded in qualitative_checks.json; very small cross-process FP32 differences can change quantized pixel hashes without materially changing the displayed quality. These additional display passes are excluded from the recorded latency measurements. A fixed-index illustration is not a random sample or a failure-only selection.

### qualitative_test_idx1890

Test cache index 1890, ID 00041/0151, chosen by fixed evenly spaced index rather than score. Top: endpoint inputs and real middle-frame target. Middle: average, Farneback, full raw student, slim raw student and frozen adaptive emitted output. Bottom: mean absolute RGB errors normalized to [0,1], using the same display range [0,0.10] for all methods, with higher values clipped in colour only. Titles use scores from the main test run. Display predictions were regenerated with the same frozen weights/configuration and checked against saved quality scores with tolerances of 0.001 dB PSNR, 1e-5 SSIM and 1e-6 MAE. Byte hashes and metric deltas are recorded in qualitative_checks.json; very small cross-process FP32 differences can change quantized pixel hashes without materially changing the displayed quality. These additional display passes are excluded from the recorded latency measurements. A fixed-index illustration is not a random sample or a failure-only selection.

### qualitative_test_idx2835

Test cache index 2835, ID 00061/0599, chosen by fixed evenly spaced index rather than score. Top: endpoint inputs and real middle-frame target. Middle: average, Farneback, full raw student, slim raw student and frozen adaptive emitted output. Bottom: mean absolute RGB errors normalized to [0,1], using the same display range [0,0.10] for all methods, with higher values clipped in colour only. Titles use scores from the main test run. Display predictions were regenerated with the same frozen weights/configuration and checked against saved quality scores with tolerances of 0.001 dB PSNR, 1e-5 SSIM and 1e-6 MAE. Byte hashes and metric deltas are recorded in qualitative_checks.json; very small cross-process FP32 differences can change quantized pixel hashes without materially changing the displayed quality. These additional display passes are excluded from the recorded latency measurements. A fixed-index illustration is not a random sample or a failure-only selection.

### qualitative_test_idx3781

Test cache index 3781, ID 00078/0651, chosen by fixed evenly spaced index rather than score. Top: endpoint inputs and real middle-frame target. Middle: average, Farneback, full raw student, slim raw student and frozen adaptive emitted output. Bottom: mean absolute RGB errors normalized to [0,1], using the same display range [0,0.10] for all methods, with higher values clipped in colour only. Titles use scores from the main test run. Display predictions were regenerated with the same frozen weights/configuration and checked against saved quality scores with tolerances of 0.001 dB PSNR, 1e-5 SSIM and 1e-6 MAE. Byte hashes and metric deltas are recorded in qualitative_checks.json; very small cross-process FP32 differences can change quantized pixel hashes without materially changing the displayed quality. These additional display passes are excluded from the recorded latency measurements. A fixed-index illustration is not a random sample or a failure-only selection.

