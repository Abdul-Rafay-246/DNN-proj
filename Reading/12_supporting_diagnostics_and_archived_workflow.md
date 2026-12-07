# 12. Supporting diagnostics and the original evaluation workflow

[Reading index](README.md) · Previous: [Glossary and evidence](11_glossary_and_evidence_index.md)

This supplement covers the measurement tools around the core models: independent motion analysis, controlled stress tests, unusual-input probes, failure mining, compression recovery, and original final-evaluation bookkeeping. These studies are already saved evidence, separate from the newer eleven-method CPU comparison.

## 12.1 Measuring the data rather than the model

The dataset analysis asks whether content differs in motion, brightness, and resolution. A higher pixel displacement can be caused partly by a higher-resolution image, so the script reports both native pixels and displacement as a percentage of image width/diagonal.

[analyze_data.py](../scripts/analyze_data.py) uses **RAFT-large**, a separate pretrained optical-flow predictor, as a motion-measurement instrument. It is not the RIFE teacher, not a student being trained, and not a third neural interpolation baseline. RAFT predicts endpoint-to-endpoint motion, whereas the interpolator predicts midpoint-to-endpoint sampling fields.

The exact implementation uses torchvision `raft_large` with `Raft_Large_Weights.C_T_SKHT_V2`, normalized RGB in `[-1,1]`, replicate padding to a divisor of eight, and **12 flow-refinement updates**. The final field is cropped back to the native image size. These are inference refinements of one prediction, not 12 optimizer steps. See the [upstream constructor](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html).

Per triplet, it records mean flow magnitude and the 95th percentile across pixels. It then summarizes those statistics across a seed-0 sample, normally 300 triplets per split; SNU easy/medium use 150 each. Only endpoint images are accessed for these data statistics.

| Saved sample | Median per-triplet mean motion, px | Same median as % image diagonal |
|---|---:|---:|
| Vimeo train | 5.66 | 1.096% |
| Vimeo validation | 5.16 | 0.999% |
| Vimeo test | 5.05 | 0.980% |
| DAVIS test | 9.82 | 1.002% |
| DAVIS skip k=3 | 33.46 | 3.416% |
| SNU hard | 5.73 | 0.451% |
| SNU extreme | 11.97 | 0.944% |

These values describe the sampled inputs, not reconstruction quality. They show why a raw-pixel comparison alone can mislead across resolutions. Estimated flow is itself imperfect; it is a proxy for motion, not ground-truth physical displacement.

Evidence: [data_analysis.json](../results/data_analysis.json), [motion table](../results/motion_table.md), and the existing report's motion figure. An older Farnebäck motion diagnostic underreported large temporal-gap motion; it has different parameters from the new Farnebäck midpoint baseline and is not interchangeable with it.

## 12.2 Controlled input-corruption stress tests

[robustness.py](../src/robustness.py) evaluates the final student, teacher, and endpoint average on **300 fixed Vimeo test triplets** in the archived final pass. It includes clean input plus six corruption families at three strengths, giving **19 input conditions** per triplet. The recorded middle target stays clean.

| Family | Actual levels | Which inputs change |
|---|---|---|
| Gaussian blur | Sigma 1,2,3 pixels | Both endpoints |
| Low light | Gamma 1.5,2,3; `x→x^gamma` on `[0,1]` | Both endpoints |
| JPEG | Quality 50,20,10 | Both endpoints |
| Gaussian noise | Standard deviation 0.02,0.05,0.10 in normalized units | Both endpoints, clipped to `[0,1]` |
| Occlusion | Grey square with side 1/8,1/4,1/3 of shorter image side | Right endpoint only; random location |
| Brightness mismatch | Multiply by 1.1,1.25,1.5 and clip | Right endpoint only |

The CPU random generator for noise/occlusion is seeded 0. The script records RGB reconstruction scores, mean scale u, and fractions exceeding flag/reject thresholds. The benchmark asks how input corruption affects clean-target reconstruction; it does not create six new trained restoration models.

### Findings worth understanding

| Condition | Student PSNR | Teacher PSNR | Student mean u | Fraction above reject threshold |
|---|---:|---:|---:|---:|
| Clean sample | 33.56 | 33.59 | 0.01010 | 0.023 |
| Noise σ=0.10 | 24.86 | 21.43 | 0.03310 | 0.997 |
| Gamma=3 darkening | 12.20 | 12.22 | 0.00658 | 0.007 |
| Occlusion side=1/3 | 25.77 | 31.32 | 0.03152 | 0.857 |
| JPEG quality=10 | 28.13 | 28.11 | 0.01612 | 0.120 |

The scale responds strongly to noise and artificial occlusion, but becomes **lower than clean** under severe darkening even though PSNR collapses. This is direct evidence that uncertainty behavior depends on the shift mechanism. It is a stronger diagnostic than assuming every unusual input must raise risk.

The student outperforms the teacher under the strongest noise condition but is much worse under the large occluder. That supports reporting condition-specific behavior; it does not establish a generally better student or calibrated uncertainty under shift.

Evidence: [robustness_vimeo_test.json](../results/robustness_vimeo_test.json) and [saved robustness chart](../results/figures/robustness_vimeo_test.png). These are archived GPU analysis records, not freshly repeated CPU timings.

## 12.3 Unusual-input probes and overlays

The same script probes endpoint combinations without an ordinary recorded midpoint target:

- **Scene mismatch:** roll right endpoints within a minibatch. This deliberately breaks matching, but does not guarantee different source-video groups for every pair.
- **Noise pair:** independent uniform random RGB images.
- **Black pair:** both endpoints zero.
- **Text/HUD:** render the same overlay on left, true middle, and right, allowing both whole-image and bottom-HUD-region reconstruction scores.

For the first three, it reports risk and threshold exceedance rather than a fabricated reconstruction target. Saved mean-scale ratios versus clean are about **10.89** for mismatched pairs, **9.80** for noise, and **0.072** for black images. Black endpoints are unfamiliar to some training contexts but simple to interpolate; “unusual” need not mean difficult.

The text/HUD result is about **32.56 dB** for the whole image and **37.85 dB** for the bottom overlay region. These region-specific scores cannot be compared as if they represented the same pixel distribution. The overlay is a synthetic diagnostic rather than an independently collected game/video benchmark.

## 12.4 Motion bins and failure selection

The robustness script groups clean cases by estimated endpoint motion using quantiles **0,25,50,75,90,100%**. The highest-motion bin has 30 cases, with mean PSNR about **32.58 dB**. The bins are not monotonically ordered in quality: the third bin is about **34.37 dB**. Scene texture, occlusion, and other factors also affect difficulty, so a motion association is not a one-factor causal result.

[explain.py](../src/explain.py) supplies archived failure mining and intermediate visualizations on ID and shift sets. The newer CPU harness separately saves its five worst adaptive outputs. Those selected tails are useful for mechanism inspection; neither tail is a random sample for estimating prevalence. Keep the fixed-index qualitative comparisons and aggregate results alongside them.

## 12.5 Does masked fine-tuning recover quality?

The unstructured study compares a masked model before and after a **180-second** fine-tune with the mask active. It also compares against the original full model. The resulting dense-shaped model cannot claim a speedup just because it contains zeros.

| Removed convolution weights | Validation PSNR before fine-tune | After fine-tune | Fine-tune updates |
|---|---:|---:|---:|
| 30% | 33.663 | 34.017 | 1,529 |
| 50% | 33.164 | 33.587 | 1,542 |

Fine-tuning recovers substantial reconstruction quality relative to immediately pruning. It combines ground-truth, teacher, and scale losses, so this recovery is not an isolated demonstration of KD alone. There is one seed per level and a fixed wall-clock rather than fixed-update budget.

Evidence: [prune_finetune.json](../results/prune_finetune.json), [pruning script](../scripts/prune_finetune.py), and [GPU efficiency evidence](../results/efficiency.json).

## 12.6 Dataset locks and the original final marker

[locked.py](../src/locked.py) checks SHA-256 entries in `data/LOCKED_SHIFT.txt` for SNU, DAVIS test, and skip datasets. Ordinary development access is refused; final access verifies identities and appends a record to `results/final_eval_log.txt`. An explicit `analysis_only` mode allows input-statistics access and logs that mode.

A lock is an implementation control against accidental tuning access, not proof that nobody ever saw the data. Earlier DAVIS exposure and already known historical ID results remain caveats.

[final_eval.py](../scripts/final_eval.py) orchestrated the original evaluation: ID variants, locked shift comparisons, development-context DAVIS results, uncertainty analyses, robustness, failure mining, and QC final evaluation. The saved [DONE.json](../results/final/DONE.json) records 13 completed subprocess stages with exit code zero. Its existence prevents casually rerunning that one-shot orchestrator.

The later CPU `course_experiment` is a distinct frozen-policy follow-up with its own manifests and final-mode checks. It does not replace the original final marker or imply the earlier workflow lacked training seeds. Old scratch probes and failed development runs are archived separately; formal evidence comes from resolved run records and explicitly scoped evaluations.

## 12.7 Reading these supporting results responsibly

Separate data description from model quality, synthetic corruption from naturally annotated defects, raw model output from a fallback policy, and evaluation jobs from optimization jobs. A stress-test label such as “noise σ=0.10” is an exact controlled condition, not a general claim about every noisy camera video. The same habit makes the entire project easier to explain and defend.

## 12.8 The complete archived efficiency measurement menu

[efficiency.py](../scripts/efficiency.py) uses more than parameter count. It estimates arithmetic with `FlopCounterMode`, counting a multiply-add as **two FLOPs**, and measures latency/memory separately. FLOPs are an operator-count proxy, not a wall-clock prediction or a complete accounting of every memory operation.

The measured resolution menu is **448×256, 854×480, and 1280×720**, with batch-one FP32 and pure FP16 paths. GPU timing uses 20 warm-ups and 100 synchronized repetitions, returning median and 90th percentile. Padding is internal: for example, height 720 becomes 768. Peak allocated GPU memory is measured at 1280×720 FP16. Additional batch-throughput measurements use **batch 8 at 720p** and **batch 32 at 448×256**. The archived CPU profiling path uses three warm-ups and ten repetitions at 448×256/720p; it is distinct from the new paired natural-image CPU timing protocol.

The complete archived summary is:

| Variant | Params, M | GFLOPs at 448×256 | Val PSNR | 720p GPU FP16 ms | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| RIFE teacher | 5.66 | 5.10 | 34.24 | 16.69 | 380 |
| Full width 1 | 3.95 | 5.33 | 34.05 | 15.84 | 361 |
| Full width 0.75 | 2.29 | 4.31 | 33.59 | 13.74 | 352 |
| Full width 0.5 | 1.09 | 3.53 | 32.59 | 13.59 | 347 |
| Full + 30% magnitude zeros, fine-tuned | 3.95 | 5.33 | 34.02 | 15.85 | 359 |
| Full + 50% magnitude zeros, fine-tuned | 3.95 | 5.33 | 33.59 | 15.87 | 359 |
| Slim width 1 | 3.92 | 3.65 | 33.98 | 15.07 | 359 |
| Slim width 0.75 | 2.27 | 2.62 | 33.46 | 13.01 | 352 |
| Slim width 0.5 | 1.07 | 1.84 | 32.52 | 12.84 | 346 |

Validation quality in this summary follows the saved evaluator path; pure-half timing casts weights and inputs, while standard FP16 autocast keeps selected operations at higher precision. The script separately compares validation precision paths, rather than assuming timing and quality arithmetic are bit-identical. It also evaluates teacher-initialized structured students **before fine-tuning**, enabling a pruning-recovery comparison, and studies scale/error association across compressed variants.

A **Pareto frontier** contains points for which no alternative is at least as good in every selected objective and strictly better in one. Frontier membership can differ for quality/parameters versus quality/latency, and for CPU versus GPU. Dense magnitude zeros lose quality without saving time here; a smaller width or cheaper head offers a different measured tradeoff. Use the [full evidence](../results/efficiency.json) for precision-specific or resolution-specific claims rather than extending this one 720p table to every operating point.
