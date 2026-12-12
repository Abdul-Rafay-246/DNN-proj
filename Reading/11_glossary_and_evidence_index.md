# 11. Glossary, parameter lookup, and evidence index

[Reading index](README.md) · Previous: [Setup](10_setup_and_reproduction.md) · Next: [Supporting diagnostics](12_supporting_diagnostics_and_archived_workflow.md)

## 11.1 Terms used throughout the project

| Term | Meaning here | Read more |
|---|---|---|
| Encoder | Learned conversion from RGB to useful spatial feature channels; ours returns four channels at full input resolution. | [Guide 3](03_interpolator_architecture.md) |
| Feature map | A channel-by-height-by-width array of learned responses. | [Guide 3](03_interpolator_architecture.md) |
| Latent feature | An internal representation passed between computation stages, without a required direct physical interpretation. | [Guide 3](03_interpolator_architecture.md) |
| Optical flow | Per-pixel two-component displacement; ours samples endpoints from midpoint coordinates. | [Guide 3](03_interpolator_architecture.md) |
| Backward warp | For each output coordinate, sample a source coordinate displaced by the flow. | [Guide 3](03_interpolator_architecture.md) |
| Occlusion | Content becomes hidden or revealed between times, so both endpoints need not show it. | [Guide 3](03_interpolator_architecture.md) |
| Coarse-to-fine | Estimate broad motion on reduced grids, then refine on larger grids. | [Guide 3](03_interpolator_architecture.md) |
| Residual | A learned change added to an existing feature or RGB estimate. | [Guide 3](03_interpolator_architecture.md) |
| Pixel shuffle | Rearrange channels into a larger spatial grid; factor 2 uses four channels per output channel. | [Guide 3](03_interpolator_architecture.md) |
| Logit | Unnormalized score before sigmoid/softmax. | [Guide 5](05_temporal_quality_classifier.md) |
| Head / backbone | Task-specific output module / main feature-processing network. | [Guides 3](03_interpolator_architecture.md), [5](05_temporal_quality_classifier.md) |
| Teacher/student | Frozen pretrained reference / smaller adapted model. | [Guide 4](04_learning_and_compression.md) |
| Distillation | Training with teacher-provided image or motion targets. | [Guide 4](04_learning_and_compression.md) |
| Structured pruning | Remove channels and physically shrink dense tensor dimensions. | [Guide 4](04_learning_and_compression.md) |
| Unstructured pruning | Zero selected individual weights while retaining tensor dimensions. | [Guide 4](04_learning_and_compression.md) |
| Width multiplier | Fraction controlling retained flow-block channels, rounded to the implemented channel grid. | [Guide 4](04_learning_and_compression.md) |
| Depthwise / pointwise | Per-channel spatial filtering / 1×1 channel mixing. | [Guide 5](05_temporal_quality_classifier.md) |
| Inverted residual | Expand channels, depthwise-filter, project back; conditionally skip between narrow tensors. | [Guide 5](05_temporal_quality_classifier.md) |
| SE | Squeeze-and-excitation: learned channel weighting from pooled spatial features. | [Guide 5](05_temporal_quality_classifier.md) |
| Calibration | Agreement between predicted confidence/error scale and observed correctness/error. | [Guides 5](05_temporal_quality_classifier.md), [8](08_metrics_evaluation_and_findings.md) |
| Temperature scaling | Fit one positive scalar dividing class logits before softmax. | [Guide 5](05_temporal_quality_classifier.md) |
| Laplace scale b | Learned normalized absolute-error scale; not a class probability. | [Guide 4](04_learning_and_compression.md) |
| Policy / route | Action-selection rule / selected processing path. | [Guide 6](06_routing_repair_and_video_execution.md) |
| Flag / reject | Request review while emitting neural RGB / emit a duplicate fallback with review, for neural midpoint decisions. | [Guide 6](06_routing_repair_and_video_execution.md) |
| Coverage | Fraction of examples accepted under a confidence threshold. | [Guide 8](08_metrics_evaluation_and_findings.md) |
| Baseline / ablation | Reference method / controlled component intervention. | [Guide 7](07_baselines_ablations_and_seeds.md) |
| Frozen weights | Parameters used for inference without optimization updates. | [Guide 7](07_baselines_ablations_and_seeds.md) |
| Bootstrap | Repeated resampling used to summarize sampling variation of a statistic. | [Guide 8](08_metrics_evaluation_and_findings.md) |
| Attribution / sensitivity | Association with a prediction / measured response to an input intervention. | [Guide 9](09_explainability_and_failure_analysis.md) |
| Memory map | Disk-backed array accessed without eagerly copying the complete array into RAM. | [Guide 2](02_data_and_experiment_design.md) |
| Hash / manifest | Content fingerprint / record of identities, settings, and execution context. | [Guide 10](10_setup_and_reproduction.md) |
| GFLOPs / latency / memory | Estimated arithmetic / measured time / storage or active allocation; they are different efficiency dimensions. | [Guide 8](08_metrics_evaluation_and_findings.md) |
| Distribution shift / OOD | Test content or input mechanisms differ from development data; OOD means out of distribution. | [Guide 12](12_supporting_diagnostics_and_archived_workflow.md) |
| RAFT | Separate pretrained endpoint-flow model used for motion measurement, not interpolation or student training. | [Guide 12](12_supporting_diagnostics_and_archived_workflow.md) |
| Codec / CRF | Video encoder-decoder / constant-rate-factor quality control; larger CRF gives lower nominal encoding quality within a codec. | [Guide 5](05_temporal_quality_classifier.md) |
| FP32 / FP16 | 32-bit / 16-bit floating-point formats; lower precision changes numerical behavior and can change hardware throughput. | [Guide 4](04_learning_and_compression.md) |
| Pareto frontier | Options not dominated on all selected objectives by another measured option. | [Guide 12](12_supporting_diagnostics_and_archived_workflow.md) |
| UI interpolation confidence | Validation risk-rank complement, not the probability that generated RGB is correct. | [Guide 10](10_setup_and_reproduction.md) |

## 11.2 Parameter lookup

| Component | Actual setting(s) | Source |
|---|---|---|
| Teacher | Practical-RIFE v4.26; 5.664776M parameters | [teacher.py](../src/models/teacher.py) |
| Student stages | Teacher indices 0/2/4; scales 16/4/1 | [student.py](../src/models/student.py) |
| Full deployment student | Width 1.0, full head, 3.945476M parameters | [architecture audit](../docs/methodology_assets/architecture_audit.json) |
| Slim comparison student | Width 0.75, slim head, 2.272468M parameters | [architecture audit](../docs/methodology_assets/architecture_audit.json) |
| Encoder | Shared 3→16→16→16→4; 6,116 parameters | [teacher.py](../src/models/teacher.py) |
| IFBlock body | Eight residual units; LeakyReLU slope 0.2 | [teacher.py](../src/models/teacher.py) |
| Flow output | Four channels, midpoint→left/right, pixel units | [warp.py](../src/models/warp.py) |
| Padding | Bottom/right replicate, divisor 64 | [student.py](../src/models/student.py) |
| Refine input/output | 17 channels → RGB residual 3 + log-scale 1 | [student.py](../src/models/student.py) |
| Log-scale bounds | −10 to 3 before exponential | [student.py](../src/models/student.py) |
| Final reconstruction recipe | L1, census 0, image KD 0.5, flow KD 0.1, scale NLL 0.1 | [final config](../configs/student_final.yaml), [L1 config](../configs/abl_loss_l1.yaml) |
| VFI updates/batch/crop | 1,500 short or 5,000 final; batch 12; crop 256 | [base config](../configs/student_base.yaml) |
| VFI LR/decay/clip | 2e−4→2e−5 cosine; weight decay 1e−4; clip 10 | [train_vfi.py](../src/train_vfi.py) |
| QC | MobileNetV3-Small, six inputs, five classes, 1.523413M parameters | [frame_qc.py](../src/models/frame_qc.py) |
| QC crop / costs | 224²; weights 1/2/1/1/2 | [qc_data.py](../src/qc_data.py), [train_qc.py](../src/train_qc.py) |
| QC optimizer budget | AdamW, 1,500 steps, batch 64, max LR 1e−3, FP32 | [CE config](../configs/qc_ce.yaml) |
| Focal | γ=2, same class costs | [focal config](../configs/qc_focal.yaml) |
| QC temperature / threshold | 0.9161884189 / 0.664 | [calibration](../results/qc/calibration.json) |
| VFI flag / reject thresholds | 0.0127453702 / 0.0227713231 | [uncertainty thresholds](../results/uncertainty_tau.json) |
| Static gate | Max 8×8 tile change ≤0.003 | [frozen policy](../configs/adaptive_cpu_validated.json) |
| Cut gate | Global change ≥0.20 AND histogram distance ≥0.65 | [frozen policy](../configs/adaptive_cpu_validated.json) |
| Repair guard | Candidate u≤flag threshold; freeze match≤0.001; glitch ratio>2 | [adaptive.py](../src/adaptive.py), [pipeline.py](../src/pipeline.py) |
| CPU evaluation | FP32, four PyTorch threads, one OpenCV thread | [manifest](../results/course_cpu/vimeo_test_frozen/manifest.json) |
| CPU timing | 100 common cases, 2 warm-ups, 3 repeats | [manifest](../results/course_cpu/vimeo_test_frozen/manifest.json) |
| Video CLI default | Longest side 1280, constant input FPS, output FPS×2 | [pipeline.py](../src/pipeline.py) |

## 11.3 Evidence index

| Question | Read this primary local evidence |
|---|---|
| What actually runs in the student? | [student.py](../src/models/student.py), [teacher.py](../src/models/teacher.py), [warp.py](../src/models/warp.py) |
| How were dimensions/counts verified? | [architecture_audit.json](../docs/methodology_assets/architecture_audit.json), [methodology builder](../scripts/build_methodology_report.py) |
| What was optimized? | [losses.py](../src/losses.py), [train_vfi.py](../src/train_vfi.py), [train_qc.py](../src/train_qc.py) |
| Which per-run values were saved? | [results/runs/](../results/runs/), [generated method tables](../docs/methodology_assets/tables.tex) |
| What decided the frozen candidate? | [validation results](../results/course_cpu/vimeo_val_20261204/VALIDATION.md), [frozen JSON](../configs/adaptive_cpu_validated.json) |
| What happened on test? | [test summary](../results/course_cpu/vimeo_test_frozen/TEST_RESULTS.md), [analysis JSON](../results/course_cpu/vimeo_test_frozen/test_analysis.json), [pair scores](../results/course_cpu/vimeo_test_frozen/per_pair.csv) |
| Where are identities and timing records? | [test-input audit](../results/course_cpu/vimeo_test_frozen/test_inputs.json), [manifest](../results/course_cpu/vimeo_test_frozen/manifest.json), [timings](../results/course_cpu/vimeo_test_frozen/timings.csv) |
| How did QC behave on shift? | [QC final results](../results/qc/qc_results_final.json) |
| How much did guards change preservation? | [seed-20 comparison](../results/course_cpu/heldout_corrupt_seed20/comparison.json), [seed-21](../results/course_cpu/heldout_corrupt_seed21/comparison.json), [seed-22](../results/course_cpu/heldout_corrupt_seed22/comparison.json) |
| What are the GPU comparisons? | [efficiency.json](../results/efficiency.json), [efficiency CSV](../docs/report_assets/efficiency.csv) |
| Do the saved CAMs pass a control? | [demo explanation](../results/course_cpu/demo_explanation/explanation.json), [second explanation](../results/course_cpu/glitch_explanation/explanation.json) |
| Where are report-ready visuals? | [complete figure folder](../results/report_figures/vimeo_test_complete/), [captions](../results/report_figures/vimeo_test_complete/CAPTIONS.md) |
| What remains from older development? | [development archive](../results/archive/development_history.zip); retired experiments are not formal active comparisons. |
| What stress and data diagnostics were saved? | [robustness test](../results/robustness_vimeo_test.json), [data analysis](../results/data_analysis.json), [masked fine-tuning](../results/prune_finetune.json), [original final marker](../results/final/DONE.json) |

The model source, resolved run configurations, and raw recorded scores take precedence over old explanatory comments. In particular, some old comments say blend fallback while the current video pipeline emits duplicates; some training module descriptions mention DAVIS while actual configuration uses Vimeo; and “no uncertainty” disables a decision rule rather than deleting a model output channel.

## 11.4 Primary references and what to read them for

These external references explain the inherited methods. Exact project settings come from the local sources above, not from defaults in a newer library documentation page.

| Reference | Use in this project |
|---|---|
| [Practical-RIFE repository](https://github.com/hzwer/Practical-RIFE) | Upstream implementation/weights underlying the v4.26 teacher; the local wrapper records the version-specific architecture. |
| [Torchvision MobileNetV3-Small documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) | Upstream constructor and pretrained-backbone context; our stem/head differ. |
| [OpenCV optical-flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html) | Dense flow concepts and the Farnebäck API used by the classical reference. |
| [Guo et al., On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html) | Scalar temperature scaling and classification confidence calibration. |
| [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391) | Gradient-weighted class activation mapping used for QC explanations. |
| [Torchvision RAFT-large documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html) | Separate pretrained optical-flow instrument used in data/motion diagnostics. |

The [methodology report bibliography](../docs/methodology_report.tex) and [IEEE report](../docs/ieee_report.pdf) also cite RIFE, Vimeo, SNU-FILM, DAVIS, pruning, distillation, focal loss, SSIM, and LPIPS. This reading set explains their project use without requiring those papers as prerequisites.

## 11.5 Questions you should now be able to answer

1. Why does a three-stage student still need both encoder features and RGB endpoints?
2. Which direction do the four flow channels point, and how does warping use them?
3. Why does the full head add substantial compute despite having only 34,820 parameters?
4. What is retained when distillation losses are removed?
5. Why are class confidence and interpolation error scale different quantities?
6. What pixels are emitted after a flag or a rejection?
7. Why does successful midpoint reconstruction not prove source-repair safety?
8. Which study has three training seeds, and which final models have only seed 0?
9. Why can risk correlate strongly with error while duplicate rejection still harms quality?
10. Which measured improvement is a tradeoff, which hypothesis failed, and which future ideas remain unevaluated?

If any answer is unclear, follow its glossary/evidence link rather than treating a model name as a substitute for understanding its operation.
