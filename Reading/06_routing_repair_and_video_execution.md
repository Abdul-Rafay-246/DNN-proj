# 6. Routing, source repair, and actual video execution

[Reading index](README.md) · Previous: [Temporal QC](05_temporal_quality_classifier.md) · Next: [Comparisons and seeds](07_baselines_ablations_and_seeds.md)

## 6.1 A policy turns predictions into actions

A **policy** is the rule that chooses an action from available signals. The neural RGB estimate and error scale do not themselves specify whether to insert, duplicate, flag, or replace anything. This distinction is why the benchmark reports both raw model output and policy output.

The implementation is split between [adaptive.py](../src/adaptive.py) and [pipeline.py](../src/pipeline.py). The selected comparison configuration is [adaptive_cpu_validated.json](../configs/adaptive_cpu_validated.json). Its scope explicitly freezes midpoint routing; QC-driven repair remains experimental.

## 6.2 Observable endpoint signals

Before running the neural model, the router computes three signals on RGB uint8 endpoints:

| Signal | Definition | Purpose |
|---|---|---|
| Global change d | Mean absolute channel/pixel difference divided by 255 | Overall amount of image change |
| Maximum tile change d_max | Divide image into an 8×8 grid; take the largest tile mean difference | Notice small moving regions hidden in the global average |
| Histogram distance h | Half the L1 distance between normalized joint RGB histograms, eight bins per channel = 512 bins | Detect strong changes in color distribution |

These are cheap observable features. They do not identify the semantics of the scene or certify that averaging is correct. Histogram distance alone can miss a cut between scenes with similar colors.

### Why use tiles?

Suppose a small moving object changes only 1% of the image. Its global change can be tiny because 99% of pixels are unchanged. A tile containing the object concentrates that change into a smaller denominator. The maximum tile mean is therefore more conservative about declaring the pair static.

An 8×8 grid is a manually specified spatial summary, not 64 separately trained networks or independent semantic object detectors. On very small images the code uses no more partitions than available pixels per axis.

## 6.3 Exact midpoint route order

![Midpoint route decision: cut hold, tile-based static average, neural prediction, then risk-based output action](assets/midpoint_routing.svg)

1. **Cut guard first:** if `d ≥ 0.20` and `h ≥ 0.65`, return left endpoint, `route=cut_hold`, decision reject, and zero neural calls.
2. **Static shortcut second:** if `d_max ≤ 0.003`, return the rounded endpoint average, `route=static_blend`, decision insert, and zero neural calls.
3. **Neural route otherwise:** run the full student once. Its frame-mean predicted error scale u determines the action below.

The global-only ablation substitutes d for d_max in step 2. Turning off a gate skips its corresponding test. Threshold 0.003 is in normalized RGB units, roughly 0.765 intensity levels on the 0…255 scale as a mean absolute difference, rather than a per-pixel maximum.

Cheap routes have no learned error-scale map. Their `u` is absent, not zero. Logging zero would falsely imply that the model predicted perfect confidence without running.

## 6.4 Neural risk decisions and the emitted image

The full student's saved thresholds come from validation percentiles:

| Rule | Threshold | Output behavior |
|---|---:|---|
| Insert | `u ≤ τ_flag = 0.0127453702` | Emit the neural image without a risk flag. |
| Flag | `τ_flag < u ≤ τ_reject` | Emit the neural image and request review. |
| Reject | `u > τ_reject = 0.0227713231` | Emit a duplicate of the preceding kept endpoint and request review. |

τ_flag is the validation 80th percentile; τ_reject is the 99th percentile. They are not probabilities or universal error tolerances. The pipeline reads `tau` as the flag boundary from [uncertainty_tau.json](../results/uncertainty_tau.json).

Reject does **not** remove the midpoint time slot. The duplicate preserves the output frame count. In log messages, “NOT inserted” means the neural prediction was not inserted; an output image still occupies that position.

The archived [uncertainty evaluator](../src/uncertainty_eval.py) also reports blend-based fallback analyses, and its saved threshold description mentions blending. The current application and new comparison use **duplicate fallback**. Those results answer different action questions and must not be substituted for one another.

The `no_uncertainty` policy ablation forces neural decisions to insert. The network still computes the scale head, and cheap routes remain enabled. It is an action ablation, not an uncertainty-head architecture ablation.

## 6.5 Source repair uses a different temporal gap

Let raw inputs be `X_i` and kept/repaired inputs be `K_i`. First set `K_0=X_0` without QC. For each later index, QC compares `K_(i−1)` with raw `X_i`.

If QC predicts frozen/glitch with confidence at least **0.664**, and there is a following raw frame, propose:

```text
candidate_i = G(K_(i−1), X_(i+1))
```

The candidate reconstructs the original time of X_i across a two-input-interval gap. It does not use the potentially corrupt X_i as an endpoint. An earlier repaired K can influence later QC and candidate estimates; the process is sequential.

Blur, compression, and low-confidence labels are kept and flagged. The last input cannot be automatically repaired with this neighbor rule because no following frame exists. Without QC calibration, the system does not load QC and preserves source frames with review indications; it can still generate midpoints.

## 6.6 The new preservation guards

![Repair policy: confident eligible defect, candidate interpolation, risk veto, class evidence, then repair or preserve with review](assets/source_repair.svg)

**Candidate-risk veto:** with `veto_uncertain_repairs=true`, the candidate must have an ordinary interpolation decision of insert, equivalently `u ≤ τ_flag`. Otherwise preserve X_i and flag it. The candidate was already computed, so vetoing does not recover that neural inference cost.

**Frozen evidence:** with `repair_evidence_guard=true`, compare the **raw** `X_(i−1)` and `X_i` using maximum tile change. Require `d_max ≤ 0.001`. Comparing raw frames prevents an earlier repair from fabricating repetition evidence. A valid static shot can also satisfy this test; it is a consistency check rather than proof of corruption.

**Glitch evidence:** on the same center-crop/resize used by QC, calculate:

```text
q = MAE(observed current RGB, candidate RGB) / max(mean(candidate b), 1e−8)
```

Both numerator and scale use normalized image units. Require **q>2.0**. A large discrepancy relative to predicted candidate error supports making a change; a small discrepancy supports preservation. The name “evidence ratio” does not make this a calibrated likelihood-ratio test or p-value.

If either enabled guard fails, retain the input and flag the reason. Without guards, the original policy can accept even an uncertain repair and only append a warning. The full candidate risk thresholds were calibrated for midpoint validation, not separately for two-gap source repair; this is an experimental limitation.

## 6.7 What the video output and CSV contain

After source decisions, insertion uses consecutive kept frames. For N source frames, the output has `2N−1` frames at `2×input_FPS`.

For 72 frames at 12 FPS, output is **143 frames at 24 FPS**. The first-to-last sample span is preserved; container duration by `frames/FPS` is half an input-frame period shorter than the original. Audio is not copied. Variable-rate timestamps are not modeled: the implementation treats the video as constant FPS.

The CSV records one row per output frame. Important fields include:

| Field | Meaning |
|---|---|
| `out_frame` | Zero-based output frame index |
| `type` | `original` input time slot or `generated` midpoint time slot |
| `src` | Input index or pair of indices |
| `qc`, `qc_conf` | Predicted class and rounded calibrated confidence for input slots |
| `u` | Mean predicted scale for neural midpoint rows, absent for cheap routes |
| `action` | Keep, repair, inserted, veto, or duplicate/review explanation |
| `route`, `reason` | Neural/static/cut decision and explanation when routing is used |
| `global_change`, `max_tile_change`, `hist_distance` | Observable routing signals |
| `neural_calls` | Midpoint route call count, not a complete count of all QC/repair computation |
| Repair evidence fields | Residual, candidate scale, ratio, and/or verified repetition signal |

`type=original` means the row occupies an original **time**, not that its pixels are unchanged. Inspect `action` to know whether it was repaired. CSV confidence/risk values may be rounded for logging; decisions use the internal values.

## 6.8 Memory and runtime behavior

The application reads the full decoded clip into memory, builds a list of kept frames, and builds the output list. It is not a streaming implementation. The default longest side is 1280; all output dimensions remain based on the decoded/resized input. RGB uint8 output payload alone is approximately:

```text
3 × width × height × (2N−1) bytes
```

At 1280×720, 30 input FPS, and 60 seconds, that output payload is about **9.95 GB decimal**. Raw source buffers, actual source replacements, tensors, activations, and interpreter overhead increase memory further, although unchanged list entries can share array references. A 16 GB machine should not treat an arbitrary 720p minute as safe based only on the parameter count.

Measured single-midpoint time excludes video decoding, encoding, QC, repair proposals, and metrics. It cannot be reported directly as end-to-end application FPS. Start with a short 640-side clip and inspect actual wall time and RAM. Resolution, clip length, motion/repair frequency, thread settings, and thermal conditions all matter.

## 6.9 Interpreting the guard tradeoff

On the held-out synthetic confirmation, the original policy harmed 3/63 clean inputs and improved 6/9 defects. Risk plus class-evidence guards harmed 0/63 and improved 3/9. This supports a preservation-versus-correction tradeoff on those fixtures. It does not certify that no clean input will ever be harmed or establish natural-defect recall.
