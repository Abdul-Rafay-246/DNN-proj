# 7. Every baseline, ablation, run family, and random seed

[Reading index](README.md) · Previous: [Routing and repair](06_routing_repair_and_video_execution.md) · Next: [Evaluation and findings](08_metrics_evaluation_and_findings.md)

## 7.1 A baseline and an ablation answer different questions

A **baseline** is a reference approach used to assess value: for example, whether a neural interpolator improves on simple averaging or classical optical flow. An **ablation** removes or changes a component while holding other factors fixed, helping attribute an effect.

A trained model, a wrapper policy around that model, and a nonlearned method can all appear in a comparison table. They are not interchangeable experimental units. Eleven method rows here do not mean eleven independently trained networks.

## 7.2 All eleven methods in the fresh CPU benchmark

| Stored method | What image is scored | Weights/training | Question answered |
|---|---|---|---|
| `duplicate` | Left endpoint copy | None | How much does predicting any motion help? |
| `average` | Rounded endpoint mean | None | Does learning avoid simple blend artifacts? |
| `farneback` | Half-flow endpoint warps averaged | No learned weights | How much does the student improve on classical motion estimation? |
| `student` | Raw full width-1 RGB | `final_s0`, 5,000-step seed 0 | Full learned reconstruction reference |
| `slim` | Raw slim width-0.75 RGB | `final_slim_w075_s0`, 5,000-step seed 0 | Quality/cost alternative |
| `student_policy` | Full RGB except duplicate on risk rejection | Reuses full checkpoint | What is the effect of the existing risk policy? |
| `adaptive` | Cut hold/static mean/full policy | Reuses full checkpoint | Can observable gates reduce neural work? |
| `no_static` | Adaptive with static shortcut disabled | Reuses full checkpoint | Is the static gate useful? |
| `global_only` | Adaptive using global static change | Reuses full checkpoint | Does local motion protection matter? |
| `no_cut` | Adaptive with cut guard disabled | Reuses full checkpoint | Is the cut gate useful? |
| `no_uncertainty` | Adaptive with forced neural insertion | Reuses full checkpoint | Does rejection improve the emitted image? |

All are scored on matched test triplets, including actual fallback images. The seven full-model-based rows reuse one final full checkpoint. The other learned checkpoint is slim. Policy comparisons require inference, not retraining.

### Farnebäck in this repository

Farnebäck estimates dense optical flow using local polynomial descriptions and a multiscale image pyramid. Here it operates on grayscale endpoints in both directions. The exact OpenCV parameters are:

```text
pyr_scale=0.5, levels=4, winsize=21, iterations=4,
poly_n=7, poly_sigma=1.5, flags=0
```

The code remaps left RGB using `grid−0.5×forward_flow` and right RGB using `grid−0.5×backward_flow`, bilinear interpolation, and `BORDER_REFLECT_101`, then rounds their mean. The endpoint-grid flows are only an approximation to the desired midpoint sampling fields. There is no learned occlusion mask. See [baseline code](../src/baselines.py) and the [OpenCV optical-flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html).

## 7.3 Additional references outside that eleven-row table

- **RIFE teacher:** external pretrained quality/cost anchor in archived GPU/shift comparisons. It was not loaded in the fresh all-test CPU run.
- **Training `base`:** three 1,500-step students using the original reconstruction recipe. This is not the final 5,000-step model.
- **Three-model ensemble:** archived uncertainty diagnostic averaging disagreement across three short L1-recipe seed models. It is not a matched-budget ensemble of three final models.
- **QC weighted CE:** the training reference compared with focal on the same five-class task. It has its own labels, metrics, and six-run experiment.
- **Magnitude-pruned fine-tunes:** dense-shaped zero-weight comparisons, not extra methods in the eleven-row timing study.

## 7.4 Formal interpolation training ablations: 15 runs

Every recipe is trained with seeds 0/1/2, 1,500 updates, batch 12, teacher initialization, full width 1, full refinement head, and the same train/validation identities. Only the listed factor changes.

| Config / run prefix | Intervention relative to base | What it does not isolate |
|---|---|---|
| `student_base.yaml` / `base` | Charbonnier reconstruction, census 1, image KD 0.5, flow KD 0.1, scale loss 0.1 | Reference recipe |
| `abl_loss_l1.yaml` / `abl_loss_l1` | L1 reconstruction and census 0 | L1 effect separately from removing census |
| `abl_no_distill.yaml` / `abl_no_distill` | Both image KD and flow KD set to zero | Initialization without pretrained knowledge; image versus flow KD separately |
| `abl_crop128.yaml` / `abl_crop128` | Crop side 256→128 | Equal total pixel exposure or equal compute budgets |
| `abl_no_aug.yaml` / `abl_no_aug` | Remove flips, rotations, endpoint reversal | Removing random cropping, which remains |

The source configs use inheritance; resolved per-run YAMLs in [results/runs/](../results/runs/) record what was actually passed to training. A base file plus overrides should be read together.

| Recipe | Seed 0 PSNR | Seed 1 | Seed 2 | Mean ± sample SD, dB |
|---|---:|---:|---:|---:|
| Base | 33.798 | 33.806 | 33.719 | 33.774 ± 0.048 |
| L1 recipe | 33.875 | 33.915 | 33.915 | 33.902 ± 0.023 |
| No KD losses | 33.556 | 33.664 | 33.673 | 33.631 ± 0.065 |
| 128 crop | 33.696 | 33.775 | 33.794 | 33.755 ± 0.052 |
| No geometric/time augmentation | 33.671 | 33.865 | 34.029 | 33.855 ± 0.179 |

L1 gains about 0.127 dB over base. No KD loses about 0.143 dB. No augmentation has higher mean than base but much more variation; the final recipe keeps augmentation. Three seeds offer limited evidence about training variability, not proof that one recipe wins in every domain.

## 7.5 Final width/head study: six seed-0 runs

| Run | Head | Width | Updates | Validation PSNR | Recorded train minutes |
|---|---|---:|---:|---:|---:|
| `final_s0` | Full | 1.0 | 5,000 | 34.047 | 8.47 |
| `final_w075_s0` | Full | 0.75 | 5,000 | 33.587 | 8.78 |
| `final_w05_s0` | Full | 0.5 | 5,000 | 32.590 | 8.92 |
| `final_slim_w10_s0` | Slim | 1.0 | 5,000 | 33.983 | 8.73 |
| `final_slim_w075_s0` | Slim | 0.75 | 5,000 | 33.463 | 8.34 |
| `final_slim_w05_s0` | Slim | 0.5 | 5,000 | 32.515 | 7.69 |

These validation scores follow the archived evaluator/precision path. Do not silently mix them with quantized CPU follow-up scores. There are no seeds 1 and 2 for the final family in the recorded formal study.

## 7.6 QC loss comparison: six runs

| Loss | Seed 0 macro-F1 | Seed 1 | Seed 2 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| Weighted CE | 0.9900 | 0.9950 | 0.9930 | 0.9927 ± 0.0025 |
| Weighted focal, γ=2 | 0.9910 | 0.9890 | 0.9900 | 0.9900 ± 0.0010 |

Everything except the loss family remains fixed in the configuration. Fresh entropy-backed training corruptions limit exact paired replay. The older aggregate QC JSON stores population SD; these tables recompute **sample SD** from raw runs. State which convention is used.

## 7.7 Frozen policy and repair ablations

The four midpoint-policy ablations change `static_shortcut`, `spatial_guard`, `cut_guard`, or `uncertainty_guard` one at a time relative to adaptive. They require no new optimization and do not modify network architecture.

The repair comparisons are:

| Stored variant | Candidate-risk veto | Class evidence | Cheap midpoint routing | Harmed clean inputs | Improved defects |
|---|---|---|---|---:|---:|
| `original` | No | No | No | 3/63 | 6/9 |
| `uncertainty_veto_only` | Yes | No | No | 0/63 | 4/9 |
| `repair_veto_only` | Yes | Yes | No | 0/63 | 3/9 |
| `adaptive` | Yes | Yes | Yes | 0/63 | 3/9 |

The name `repair_veto_only` is historical: it enables **both** candidate-risk and class-evidence guards. There is no evidence-only arm. Existing midpoint risk fallback remains active in every repair row. Harm/improvement compare reference MSE at original input time slots, with a difference tolerance of 1e−8.

## 7.8 Randomness ledger

| Process | Actual seed(s) | What is repeated |
|---|---|---|
| Training-list subset and group split | Python 0 | One common split |
| Formal VFI recipe study | 0,1,2 | Independent trained model/new-head and sampling streams |
| Quick validation selection | NumPy 123 | One fixed 128-case checkpoint-selection subset |
| Final width/head models | 0 only | Six different configurations, one seed each |
| Magnitude fine-tunes | 0 | Two masking levels, one fine-tune each |
| QC model training | 0,1,2 | Model initialization/global state; not replayable entropy-backed corruptions |
| Fixed QC validation | 10,000+i | Deterministic sample i |
| Fixed QC ID test | 30,000+i | Deterministic sample i |
| QC shift | Base 20,000 | Fixed shift synthesis |
| Synthetic routing content | 0,1,2 | Input content, same frozen weights |
| Repair confirmation | 20,21,22 | Input content and speed, same frozen weights |
| Natural CPU `--all` | Ordering seed 0 | All cases once; no new training seeds |
| Timing subset | NumPy 123 | Same 100 cases across methods |
| Timing repeats | Three measurements | Runtime variation, not model variation |
| Group bootstrap | NumPy 0, 2,000 resamples | Source-group sampling uncertainty of frozen predictions |
| CAM random-mask control | NumPy 0 | One fixed 20% mask per explained example |

Python, NumPy, PyTorch, data-loader generators, and workers are seeded where implemented. CUDA permits nondeterministic kernels for speed. The QC entropy issue is additional to that. Reproducible fixed evaluation is a stronger claim here than bit-identical retraining.

For three training scores, sample SD uses denominator `n−1=2`. Standard deviation across timing repeats or synthetic content must not be presented as training-seed SD. Natural `summary.csv` has count 1 at its seed-summary level because `--all` used one ordering seed; there are still 3,782 triplets in the raw quality records.

## 7.9 Complete optimization count

`5 recipes×3 seeds + 6 final variants + 2 QC losses×3 seeds = 27 core jobs`.

Two masked-pruning fine-tunes bring this to **29 optimization jobs**. The ensemble reuses existing short-run weights. Classical baselines, routing ablations, repair policies, timing repeats, bootstrap resamples, and figure generation add **zero training jobs**.
