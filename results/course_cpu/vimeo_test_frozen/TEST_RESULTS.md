# Final frozen-policy test comparison

Completed on the i3-1315U CPU, four PyTorch threads, FP32, native 448×256. Experiment elapsed time: **27.93 minutes** (1675.6 seconds). Model initialization precedes the manifest timer.

## What was evaluated

All **3,782 official Vimeo test triplets** on the same 11 approaches: **41,602 quality records**. Each triplet has two endpoint inputs and a real middle-frame target. Models, routing thresholds and saved uncertainty calibration were frozen after validation; none was selected or retrained on test results.

Quality scores use every triplet. Latency is measured independently on a fixed common sample of 100 triplets, three repeats and two warmups per method/resolution. Each table latency averages the pair medians. Timed outputs were checked against quality-pass output hashes. Prediction reuse between policy variants speeds the quality pass but is excluded from latency measurements.

**This is midpoint reconstruction, not upscaling, blur removal or a new test of QC-requested source repairs.** The two trained networks are the full and slim students. Duplicate/average/Farneback are baselines; policy variants share the full student weights. The teacher was not loaded in this CPU run.

## Main results

| Approach | Mean PSNR (dB, higher better) | SSIM (higher better) | CPU midpoint latency (ms, lower better) | Calls/pair |
|---|---:|---:|---:|---:|
| Duplicate endpoint | 22.7894 | 0.71491 | 0.02 | 0.0000 |
| Endpoint average | 25.6068 | 0.75449 | 0.39 | 0.0000 |
| Farneback optical flow | 32.1137 | 0.92984 | 44.25 | 0.0000 |
| Full student (raw) | 33.3771 | 0.95038 | 83.26 | 1.0000 |
| Slim student (raw) | 32.8314 | 0.94428 | 62.11 | 1.0000 |
| Existing uncertainty policy | 33.1643 | 0.93892 | 82.11 | 1.0000 |
| Frozen adaptive policy | 33.1643 | 0.93892 | 85.71 | 1.0000 |
| Without static shortcut | 33.1643 | 0.93892 | 85.30 | 1.0000 |
| Global-only static check | 33.1639 | 0.93892 | 85.16 | 0.9997 |
| Without cut guard | 33.1643 | 0.93892 | 85.41 | 1.0000 |
| Without uncertainty rejection | 33.3771 | 0.95038 | 84.72 | 1.0000 |

## What the results mean

The full student reconstructs the true midpoint at 33.3771 dB / 0.95038 SSIM. Its gains over duplication, simple averaging and classical optical flow can be read directly from the same-case table. Paired scatter plots show exceptions rather than assuming every neural prediction wins.

The slim student changes PSNR by -0.5457 dB versus the raw full student and reduces measured midpoint latency by 25.4%. This is a measured quality/cost trade-off, not a quality improvement.

Farneback changes PSNR by -1.2634 dB versus the raw full student and reduces latency by 46.8%. It requires no learned interpolation weights or training.

The adaptive candidate changes mean PSNR by +0.0000 dB versus the existing policy, changes 0 emitted outputs, skips 0/3782 neural calls, and changes measured latency by +4.4%. Routes: {'student': 3782}. A positive latency change is overhead. These measurements decide whether a natural-test speed benefit was demonstrated; synthetic still/cut savings alone do not establish that benefit.

The original uncertainty policy rejects 91 triplets and emits a duplicate endpoint for them. Its mean PSNR difference from raw full-student predictions is -0.2128 dB. Among the rejected cases, 0 improve and 91 worsen versus emitting the raw prediction. Decision counts: {'insert': 2869, 'flag': 822, 'reject': 91}. Flagged predictions are still emitted; a flag requests review.

Predicted scale and observed raw MAE have Pearson correlation 0.904 and rank correlation 0.918. Association with difficulty does not prove that duplicate rejection improves reconstruction, that uncertainty is calibrated under shift, or that source repair is safe. The uncertainty/error and frozen-rejection figures make these different questions visible.

The global-only static-check ablation changes 1 outputs versus the spatially guarded adaptive policy. Per-case quality and signal differences are recorded in test_analysis.json. A small global average can conceal localized motion; this ablation is descriptive evidence, not a claim of an overall adaptive speedup.

## Pairing and source-group intervals

The group-bootstrap table uses 2,000 resamples of the 78 source-video groups, preserving all evaluated triplets within sampled groups. Intervals describe test-group sampling variation for these frozen weights. They are not new training seeds, learned confidence guarantees or proof of new-domain generalization. The source-group scores and per-case paired gains are exported as CSV.

| Candidate minus reference | Mean PSNR gain (dB) | 95% group-bootstrap interval |
|---|---:|---|
| Farneback optical flow minus Full student (raw) | -1.2634 | [-1.3175, -1.2136] |
| Slim student (raw) minus Full student (raw) | -0.5457 | [-0.5709, -0.5233] |
| Frozen adaptive policy minus Existing uncertainty policy | +0.0000 | [+0.0000, +0.0000] |
| Existing uncertainty policy minus Full student (raw) | -0.2128 | [-0.2682, -0.1614] |

## Figures to use in the report

All figure files are in `results/report_figures/vimeo_test_complete/`, with PNG, PDF, CSV source tables, `CAPTIONS.md` and `figure_manifest.json`.

- `routing_quality_latency.pdf` and `routing_pareto.pdf`: quality versus measured CPU cost.
- `routing_example_distributions.pdf`, `routing_paired_quality.pdf`: individual-case variation and baseline comparisons.
- `routing_source_group_bootstrap.pdf`: paired mean differences with group-sampling intervals.
- `routing_uncertainty_error.pdf`, `routing_frozen_rejection_impact.pdf`: risk/error association and the actual effect of frozen rejection.
- `routing_routes.pdf`, `routing_decisions.pdf`, condition heatmaps: behavior of the routing gates and decisions.
- `training_ablations.pdf`, `training_validation_progress.pdf`: the previously saved independent training-seed study.
- `repair_preservation_tradeoff.pdf`, `repair_quality_review_runtime.pdf`: the previously saved synthetic repair confirmation, separate from this natural midpoint test.
- `natural_baselines.pdf`, `qc_confusion.pdf`, `qc_shift_calibration.pdf`, `model_efficiency.pdf`: explicitly archived teacher/student reference, QC and GPU evidence. They were not rerun on CPU here.

There are **26 PNG/PDF figure pairs**: 13 analyze the fresh midpoint test, five show fixed-index qualitative baseline comparisons, and eight show explicitly selected historical/context evidence. The five fixed qualitative indices are declared in `qualitative_plan.json`, and display predictions were regenerated and checked against saved quality scores; byte-hash matches and small cross-process FP32 differences are logged in `qualitative_checks.json`. The original evaluator and its same-process uncached timing outputs matched exactly. Their short additional forward passes are excluded from measured latency. Five worst adaptive-output panels are also saved in the test run's `failures/` directory. Dense scatter points are rasterized within PDF figures; axes and labels remain vector graphics.

## Five lowest-scoring adaptive examples

| Case | Adaptive PSNR | Raw full PSNR | Farneback PSNR | Route / decision |
|---|---:|---:|---:|---|
| vimeo_test_s0_idx2074 | 10.86 | 22.68 | 21.13 | student / reject |
| vimeo_test_s0_idx940 | 12.82 | 24.78 | 25.39 | student / reject |
| vimeo_test_s0_idx1185 | 12.85 | 28.67 | 16.42 | student / reject |
| vimeo_test_s0_idx1779 | 13.22 | 21.71 | 21.30 | student / reject |
| vimeo_test_s0_idx2077 | 13.30 | 26.50 | 26.61 | student / reject |

These examples were selected after scoring as the five lowest adaptive PSNR cases. They are failure diagnostics, not a random visual sample. Scene-specific causes require inspecting the panels and underlying footage; a score difference alone does not establish a semantic cause.

## Evidence limits and report claims

- The official Vimeo test cache has 78 source groups. Test and validation have zero identical triplet IDs, but all four validation groups also appear in test. Test IDs are disjoint from the saved 15,000-ID training pool; 73 inferred training source groups also appear in test. This is the conventional in-distribution split, not a new source-disjoint or shifted-video benchmark.
- The original benchmark results were already known. This is a frozen-policy follow-up comparison, not a newly blind test of the entire project. No settings were changed after test access.
- Quality is scored on quantized RGB outputs, including actual duplicate fallbacks. GPU FP16 historical scores need not match CPU FP32 scores exactly.
- Timing excludes model load, video decode/encode, QC classification, source repair and metric computation. Do not convert this table directly into an end-to-end video FPS claim.
- No fresh training, QC test, natural defect-annotation test, two-frame-gap repair calibration, LPIPS pass or teacher inference was performed. LPIPS/teacher/QC figures supplied in the context section are archived measurements.
- Preserve negative findings. A safe mean-quality budget or a good uncertainty/error correlation does not by itself demonstrate a CPU-saving or repair-quality improvement.

## Reproducibility checks

Verified matched case counts, all 11 methods, 100 timed pairs per method, three repeats, finite quality metrics, source hashes, frozen model/config/calibration identity, source-group ID hashes, figure-source checksums and complete figure files. No Git commands were run. Existing validation results and the original final-evaluation marker remain intact.

Machine-readable results: `test_analysis.json`; raw scores: `per_pair.csv`; uncached timings: `timings.csv`; execution/config/data provenance: `manifest.json`, `experiment_source.py`, `uncertainty_tau_snapshot.json`, `test_inputs.json`.
