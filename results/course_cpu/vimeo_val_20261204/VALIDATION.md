# Frozen-model validation — 4 December 2026

Completed on the i3-1315U CPU with four PyTorch threads, native 448×256 RGB, FP32.
Wall time inside the experiment manifest: **494.9 seconds (8.25 minutes)**, including loading cached cases, quality, timing and diagnostic panels. Model initialization precedes this timer.
Quality pass: 273.8 seconds. Uncached timing pass: 217.8 seconds.

## Protocol

- All 781 validation triplets were scored once on the same 11 methods: 8,591 quality records.
- One ordering seed (0); no newly trained seeds. Prior trained-seed evidence remains separate.
- Timing uses the same fixed 100-pair sample for every method, three repeats and two warmups per method/resolution. Table entries average per-pair median latency.
- During quality scoring, frozen full/slim predictions were shared between policies. Timings use independent uncached execution. All 1,100 timed outputs exactly matched the quality-pass output hashes.
- Validation IDs are unique and frame indices/metadata are consistent. Validation contains four clip groups: 00012, 00030, 00076, 00077. Coverage is limited; a case count of 781 is not 781 independent source groups.
- No test arrays/IDs were opened. No training or Git commands were run.

## Measured results

| Method | PSNR (dB) | SSIM | CPU latency (ms) | Calls/pair |
|---|---:|---:|---:|---:|
| duplicate | 23.0473 | 0.71578 | 0.03 | 0.000 |
| average | 25.8197 | 0.75339 | 0.47 | 0.000 |
| farneback | 32.6224 | 0.93167 | 45.58 | 0.000 |
| student | 34.0255 | 0.95287 | 82.97 | 1.000 |
| slim | 33.4439 | 0.94635 | 64.33 | 1.000 |
| student_policy | 33.9479 | 0.94899 | 83.34 | 1.000 |
| adaptive | 33.9479 | 0.94899 | 86.11 | 1.000 |
| no_static | 33.9479 | 0.94899 | 86.62 | 1.000 |
| global_only | 33.9479 | 0.94899 | 87.02 | 1.000 |
| no_cut | 33.9479 | 0.94899 | 87.07 | 1.000 |
| no_uncertainty | 34.0255 | 0.95287 | 86.45 | 1.000 |

## Decision and limitations

Frozen candidate: `configs/adaptive_cpu_validated.json`. It retains the predeclared static threshold 0.003 and cut thresholds 0.20/0.65, together with the existing uncertainty calibration. Model, calibration, implementation, validation-cache and result hashes are recorded. `validation_decision.json` states the selection rule and cost findings.

Adaptive and existing-policy emitted pixels match on all 781 triplets: mean PSNR delta is 0.0000 dB, within the declared 0.2 dB budget. All adaptive pairs used the neural route; neither static nor cut shortcuts triggered. Therefore this set cannot establish shortcut sensitivity or a CPU-saving benefit. Adaptive latency is 86.11 versus 83.34 ms for the existing policy, about 3.3% overhead in this run.

The raw student performs better than either uncertainty-rejection policy on this reconstruction benchmark (34.0255 versus 33.9479 dB). Flagging and rejection may support review, but this observation does not establish an accuracy gain from rejection.

`static_threshold_sensitivity.csv` is an exploratory reconstruction from the already measured average/duplicate/student-policy scores. Increasing the static threshold to 0.06 would skip only 22/781 calls (2.82%), change mean PSNR by -0.0697 dB, and lose up to 5.59 dB on one pair. Threshold 0.075 loses 0.2463 dB on average, beyond the mean-quality budget. Alternative runtimes were not measured. This diagnostic did not modify the retained candidate.

Freezing permits a reproducible follow-up comparison; it does not promote the router as faster. QC-driven source repair, harmful clean edits, defect correction recall, two-frame-gap repair calibration and QC attribution are outside this midpoint-triplet evaluation. Keep the earlier synthetic repair/explanation evidence separately identified.

## Later test run and figures

The test run and report figure export are in Section 10 of `NEW_RUN.md`. Test mode requires `--final` and the frozen candidate; changed routing settings, interpolation checkpoints, uncertainty calibration or interpolation implementation are rejected before opening the test dataset.

At this measured validation rate, a 3,782-triplet native-resolution cache would take roughly 25–35 minutes with `--all --fast-quality --timing-n 100 --repeats 3`. This is a scaling estimate, not a measured test runtime. The test cache size/content has not been inspected in this work.

`pareto.png` and `failures/` are validation diagnostics. Final comparison/report figures should be exported from the later test run. The figure exporter was checked against these saved validation results in a temporary directory; final test figures were not generated.
