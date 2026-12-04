# Report figure captions

Use the PDF figures in LaTeX and PNGs in slides.

## routing_quality_latency

Static and cut fixtures excluded; actual emitted fallbacks are scored. Error bars are sample SD across content/sampling-seed means, not training uncertainty. Latency uses each pair's median timing repeat.

## routing_pareto

Static and cut fixtures excluded; actual emitted fallbacks are scored. The key lists every operating point without overlapping labels. Dominance is computed on point means.

## condition_psnr

All conditions included, averaged over content/sampling seeds. Perfect static matches can inflate PSNR; cut ground truth is a declared left-hold convention.

## condition_latency

All conditions included, averaged over content/sampling seeds. Perfect static matches can inflate PSNR; cut ground truth is a declared left-hold convention.

## condition_neural_calls

All conditions included, averaged over content/sampling seeds. Perfect static matches can inflate PSNR; cut ground truth is a declared left-hold convention.

## condition_psnr_gain_over_existing_policy

Paired per-condition PSNR differences relative to student_policy. Positive values favour the row method; zero identifies equal quality. Static/cut conventions are excluded.

## routing_routes

Observed frequencies on the declared fixture mixture. Routes concern midpoint generation, excluding QC-requested repair calls.

## routing_decisions

Observed frequencies on the declared fixture mixture. Routes concern midpoint generation, excluding QC-requested repair calls.

## repair_preservation_tradeoff

Frame counts are pooled across supplied clips, with explicit denominators. Undefined recall/precision is left undefined. Known-defect edit precision does not establish that an edit improves the defect.

## repair_quality_review_runtime

Each point is one supplied fixture, not a timing repetition. Reference videos are independently encoded. Runtime excludes loading, decoding, encoding and metrics. Larger review workload and changed quality must be considered alongside source preservation.

## training_ablations

Independent training seeds; fixed 1500 iterations. Dots show runs; diamonds and bars show mean and sample SD. Higher PSNR/SSIM and lower LPIPS are preferred. Source provenance is explicit; these are not newly executed training runs.

## training_validation_progress

Thin lines are individual training seeds; thick lines are means at recorded checkpoints. Fixed-subset checkpoint scores differ from final full-validation scores. No unrecorded training-loss curve is invented.

## natural_baselines

Saved raw-prediction comparisons on vimeo_val only, using the shared metric implementation. LPIPS is lower-better. This is separate from frozen-policy emitted-output scoring. Full dataset evaluation seconds are not per-frame latency.

## qc_confusion

Counts and row-normalized recall by true defect class. Shifted footage/corruptions are separate from ID and validation.

## qc_shift_calibration

Saved QC metrics after temperature scaling. ECE is lower-better; macro-F1/recall are higher-better. The dashed targets are project requirements, not inferred confidence intervals. ECE summaries cannot reconstruct a reliability curve; use the original qc_calibration*.png outputs for reliability bins.

## model_efficiency

Saved GPU efficiency study, separate from CPU routing. Quality uses validation FP16 autocast; latency uses pure FP16 at 720p. Read the original study for that precision distinction. Single model variants have no invented seed error bars.

## Interpretation and provenance

- Routing source: /media/sel68/New_Volume/GitHub/DNN-proj/results/course_cpu/synthetic_cpu_final_s012; cpu; threads=4; split=synthetic; 192x128; original timer scope: RGB uint8 inputs -> emitted RGB uint8 midpoint; routing, transfers and model included; loading/I-O/metrics excluded. Synthetic content seeds and repeats are not training runs.
- Repair rates pool raw per-input records; repeated copies of the same input are rejected. Timings in repair_per_clip.csv include QC/repair/all midpoint generation, unlike routing-only timing.
- Training records explicitly supplied from /media/sel68/New_Volume/GitHub/DNN-proj/results/runs; counts per config: {'abl_crop128': 3, 'abl_loss_l1': 3, 'abl_no_aug': 3, 'abl_no_distill': 3, 'base': 3}. Inspect run_info.json to identify original hardware/dates. Missing seeds are not inferred.
- Baseline records absent on vimeo_val: ['farneback']. They were omitted, not inferred; run src.evaluate for the missing comparisons.
