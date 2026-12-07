# 4. How the models learn, and how the student is compressed

[Reading index](README.md) · Previous: [Interpolator architecture](03_interpolator_architecture.md) · Next: [Temporal QC](05_temporal_quality_classifier.md)

## 4.1 Three different meanings of “using a teacher”

A **teacher** is a larger or better established model that supplies useful knowledge to a student. Here it is pretrained Practical-RIFE v4.26, frozen during student training. Three mechanisms must be distinguished:

1. **Weight inheritance:** copy the teacher's encoder and selected flow-block weights into the student before training starts.
2. **Image distillation:** penalize disagreement between the student RGB image and the teacher RGB image during training.
3. **Flow distillation:** penalize disagreement between each student flow estimate and the teacher's final flow.

**Knowledge distillation (KD)** refers to the latter training supervision. Unlike classification KD, this project does not match softened class probabilities with KL divergence. It regresses images and motion fields. Removing KD losses does not remove inherited pretrained weights.

The teacher runs only to provide student-training targets or as an explicitly requested evaluation reference. It is absent from ordinary student inference. The teacher's original external training cost is not included in this project's training ledger.

![Training supervision separates inherited initialization, ground-truth reconstruction, teacher image/flow targets, and error-scale learning](assets/training_supervision.svg)

## 4.2 Structured channel pruning

**Structured pruning** physically removes whole channels and slices the connected weights. This reduces dense tensor dimensions, so ordinary dense convolutions can execute less work. It differs from setting individual weights to zero while leaving tensor shapes unchanged.

For an original retained-block width `C₀`, the implemented width is:

```text
C = max(16, 8 × round(w C₀ / 8)),   w ∈ {1, 0.75, 0.5}
```

Widths are multiples of eight with a minimum of 16. For `w=0.75`, `192/96/32` becomes `144/72/24`.

The code scores teacher channel k by summing `|β_j,k| × L1(filter_j,k)` across the eight residual convolutions in that flow block. β is the learned residual-channel scale. It keeps the top C channels and sorts their indices before copying. The first downsampling convolution has C/2 channels, selected separately by filter L1 magnitude.

The implementation consistently slices incoming/outgoing convolution dimensions, biases, residual scales, and transposed-convolution inputs. The final 13 output channels and the endpoint encoder remain fixed. The new refinement head is initialized independently.

This is a magnitude-based importance heuristic. It is not a learned architecture search, and it does not prove that the deleted channels were semantically irrelevant. Fine-tuning adapts the surviving network.

## 4.3 Why the workflow uses pretrained correspondences

Archived development attempts found a small scratch student predicting almost zero motion and an approximately 50/50 blend. That is a plausible low-effort image-loss solution during short training: reproduce the endpoint average instead of solving correspondence.

Teacher inheritance supplies an already useful motion estimator. Image and flow KD then constrain its shorter/pruned version. The formal no-KD ablation asks whether those extra losses help **after** this initialization; it is not a controlled pretrained-versus-scratch study.

## 4.4 The complete interpolation objective

Let `Î` be student RGB, `I_M` the recorded middle image, `I_T` the teacher RGB, `F_j` each of the three student flows, and `F_T` the teacher's final flow.

```text
L = L_reconstruction
    + λ_census L_census
    + 0.5 Charbonnier(Î, I_T)
    + 0.1 × mean_j Charbonnier(F_j, F_T)
    + 0.1 L_scale
```

See [losses.py](../src/losses.py) for the implementation. The selected final recipe uses **L1 reconstruction and no census term**. The baseline uses **Charbonnier reconstruction and census weight 1.0**. Image KD, flow KD, and scale-loss weights otherwise remain as above.

### Reconstruction losses

L1 is mean absolute RGB difference. Charbonnier uses `mean(sqrt(error² + ε²))`, with `ε=0.001`. It behaves similarly to L1 away from zero but has a smooth derivative around zero.

The census term compares local intensity patterns rather than only absolute RGB values. The code converts RGB to grayscale using weights 0.299/0.587/0.114 and multiplies by 255. A 7×7 neighborhood produces neighbor-minus-center differences `d`, transformed as `d/sqrt(0.81+d²)`. The comparison of two transformed neighborhoods uses `q/(0.1+q)`, where q is squared difference. It ignores a three-pixel border and averages over the 49 offsets.

The L1 ablation changes both the reconstruction family and the census weight. Treat this as one **reconstruction recipe** intervention; the experiment does not isolate those two changes from each other. LPIPS has configured loss weight zero and is used as an evaluation metric instead.

### Image and flow supervision

The teacher receives the same augmented endpoints as the student. Image KD matches the teacher's RGB output. Flow KD matches all three student stage outputs to the teacher's final full-resolution four-channel flow and averages those three losses.

Ground truth still supplies the main reconstruction target. The teacher is helpful supervision, not assumed perfect. A compressed student can occasionally outperform its teacher on an individual example without invalidating this setup.

## 4.5 Learning the error scale

The refinement head outputs one log-scale `ℓ` per pixel. Define `b=exp(ℓ)`, and let `e` be mean absolute RGB error at that pixel. The scale objective is:

```text
e       = mean_RGB |I_M − stop_gradient(Î)|
L_scale = mean_pixels [ e × exp(−ℓ) + ℓ ]
```

This is the scale-dependent part of a Laplace negative log-likelihood. For a fixed expected absolute error e, minimizing `e/b + log(b)` favors `b=e`. This motivates interpreting b as an error scale. It does not make it the probability of “bad frame,” or guarantee calibrated error on another domain.

A Laplace distribution is a symmetric distribution around a central prediction with density decreasing exponentially with absolute distance. Its scale controls the typical absolute error. Negative log-likelihood turns assigning high density to the observed target into a loss; constants irrelevant to this optimization are omitted here.

**Stop gradient** means the error calculation is not allowed to send gradients directly through its `Î` argument. The scale loss still trains the head and shared upstream features. As those features are also used for RGB generation, the scale objective can indirectly affect RGB learning. The docstring's stronger suggestion that shared RGB learning cannot be affected should not replace this computation-graph interpretation.

The returned log-scale is clamped to `[−10,3]`. Negative total loss is possible because `log(b)` can be negative; this alone does not imply numerical failure.

## 4.6 Optimizer and training settings

| Setting | Interpolation study |
|---|---|
| Optimizer | AdamW, default betas 0.9/0.999, default epsilon 1e−8 |
| Weight decay | 1e−4 |
| Learning rate | Peak 2e−4; cosine decay target 2e−5 |
| Warm-up | Linear, first min(100, max(1, iterations//10)) updates; 100 updates for both formal budgets |
| Gradient norm clipping | 10 |
| Batch | 12 triplets |
| Crop | 256×256; 128×128 only for that ablation |
| Data workers | 2 |
| Precision in archived training | CUDA BF16 autocast; no GradScaler |
| Ablation budget | 1,500 optimizer updates per run |
| Final-model budget | 5,000 updates per run |
| Checkpoint checks | Every 500 updates in short runs, every 1,000 in final runs |
| Checkpoint selection | Highest PSNR on a fixed 128-example validation subset, selected with NumPy seed 123 |
| Reported final validation | Best checkpoint evaluated on all 781 validation triplets |

A **step/update** is one minibatch weight update. An **epoch** traverses a dataset once. The code controls steps, repeatedly cycling its loader. The 1,500-step budget processes 18,000 cropped triplet instances; 5,000 steps process 60,000. These are not necessarily unique triplets or equivalent independent samples.

AdamW adaptively scales updates using running gradient statistics and applies weight decay separately from that adaptive update. The cosine schedule smoothly lowers the learning rate after a warm-up ramp. Gradient clipping limits the total gradient norm to reduce extreme updates. QC's OneCycle schedule instead increases and then decreases its learning rate over the run; it uses the separate maximum and warm-up settings in Guide 5.

**BF16** stores floating-point values with a wider exponent range than FP16 but fewer mantissa bits. Mixed precision uses lower-precision operations where selected while retaining other operations in FP32. The saved CPU inference comparison uses FP32, not BF16.

Best-checkpoint selection should be called validation checkpoint selection rather than “training stopped early”: the runs complete their fixed update budgets. End-of-run `last.pt` also stores optimizer state for resumption; `best.pt` is the selected model.

## 4.7 Final model family and slimming

Six final variants use the selected L1 recipe, seed 0, and 5,000 updates each: full/slim heads at widths 1.0/0.75/0.5. They initialize from their corresponding teacher slices and train as separate runs. They are not continuations of the 1,500-step ablation checkpoints.

The slim head moves refinement computation from half resolution with 32 channels to quarter resolution with 16 channels. The same output types remain available, but finer corrections and scale structure can be harder to express. The archived matched-width study separates the head effect from width reduction. The fresh CPU full-versus-slim comparison changes both.

## 4.8 Additional unstructured pruning experiment

Two extra jobs globally mask the smallest 30% or 50% of convolution weights in the final full model, then fine-tune with masks active for **180 seconds**, learning rate **2e−5**, seed 0. Their saved update counts are 1,529 and 1,542. Before/after comparisons require no separate training jobs.

This is **unstructured magnitude pruning**. Removing the mask mechanism retains the zeroed values in a dense model. The tensor shapes and dense operations still exist, so the experiment does not demonstrate a sparse-kernel speedup. It is also not quantization: quantization reduces the representation precision of weights/activations and needs separate implementation and measurement.

## 4.9 Training-time accounting

The 15 interpolation ablation, six final interpolation, and six QC jobs total **27 core runs** and **120.32 recorded GPU minutes**. Adding the two 180-second fine-tunes gives **29 optimization jobs**, about **126.32 minutes** of those recorded budgets.

This is not the complete wall time of every download, failed attempt, probe, evaluation, and setup activity. VFI run timers include inline validation; QC timers stop before final validation. The original teacher's external training is excluded. A recollection of a nine-hour workflow cannot be converted into a measured nine-hour final-student run.

The individual final VFI timers range from about 7.69 to 8.92 minutes on the archived GPU setup. These values do not predict CPU training duration. Existing weights allow the baseline/policy follow-up without retraining; the current training entry points themselves assume CUDA.
