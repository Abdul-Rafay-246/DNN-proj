# 1. The problem and the complete system

[Reading index](README.md) · Next: [Data and experimental design](02_data_and_experiment_design.md)

## 1.1 What “improving frames” means here

This project performs two specific operations. **Video frame interpolation (VFI)** estimates an image at a time between two observed images, making motion appear smoother. **Source-frame repair** replaces a suspected bad observed image with an estimate obtained from its neighbors. The system also produces a review log.

It does not contain a dedicated super-resolution network, a learned deblurring model, or a general video denoiser. A generated midpoint can look cleaner than an endpoint, but that does not establish general restoration ability. Blur and compression are detected and sent for review; the current policy does not automatically restore them.

Let three real consecutive images be `I_L, I_M, I_R`. During interpolation training, the model receives `I_L` and `I_R` and learns to predict the hidden `I_M`. During ordinary video conversion, all source images are available, and the model inserts a new midpoint between every adjacent kept pair.

For a moving ball, copying the left image leaves the ball at its old position. Averaging the endpoints creates two translucent balls. Interpolation attempts to infer the intermediate ball position and its visibility.

## 1.2 Three decisions, three kinds of evidence

| Decision | Information available at application time | What a useful evaluation measures |
|---|---|---|
| Spend a neural inference? | Differences between endpoints, color distributions, routing thresholds | Neural calls, emitted midpoint quality, measured time |
| Replace an observed frame? | QC class/confidence, neighboring frames, candidate risk, observable defect evidence | Harmful edits to clean inputs and successful correction of defects |
| Request review? | QC confidence, defect class, interpolation risk, reason for veto/rejection | Defect recall, confidence reliability, and review workload |

An interpolation network may be accurate on average and still produce a harmful replacement for a perfectly valid frame. A classifier may recognize a defect but propose a replacement that is worse. A risk estimate can identify hard examples while the chosen fallback still reduces quality. These are the reasons for separate experiments.

## 1.3 The complete application path

![Two-pass video system with separate preservation, generation, and review decisions](assets/system_overview.svg)

1. **Decode and resize.** Read RGB frames and the input FPS. Optionally reduce the longest side. This is an implementation convenience and changes the resolution of the evaluated application output.
2. **Inspect source frames.** A temporal quality classifier, or QC, compares the previous kept image with the current raw image. It predicts clean, frozen, blur, compression, or glitch.
3. **Propose eligible repairs.** A confident frozen/glitch prediction can trigger interpolation across the suspect image, using the previous kept image and the following raw image.
4. **Apply optional preservation guards.** Candidate risk and class-specific evidence can veto the repair, leaving the observed source image in place with a review flag.
5. **Generate new midpoints.** Between the resulting kept images, use either the neural model directly or the optional adaptive router.
6. **Write video and decisions.** Emit `2N−1` images at twice the input FPS and one decision-log row per output image.

The reference path without `--policy` uses the existing uncertainty-based decisions, but does not enable adaptive cheap routes or the new repair guards. Supplying a policy enables those options. See [Guide 6](06_routing_repair_and_video_execution.md) for exact behavior.

## 1.4 The components and their responsibilities

| Component | Implementation | Responsibility |
|---|---|---|
| Frozen teacher | [teacher.py](../src/models/teacher.py) | Provides pretrained correspondence knowledge and training targets. |
| Student interpolator | [student.py](../src/models/student.py) | Predicts midpoint RGB, motion fields, blend mask, and an error-scale map. |
| Backward warp | [warp.py](../src/models/warp.py) | Samples endpoint images using predicted midpoint-to-endpoint coordinates. |
| QC classifier | [frame_qc.py](../src/models/frame_qc.py) | Predicts a five-way defect label from current appearance and temporal change. |
| Adaptive midpoint router | [adaptive.py](../src/adaptive.py) | Chooses cheap averaging, cut hold, or neural interpolation. |
| Video system | [pipeline.py](../src/pipeline.py) | Connects QC, repair, insertion, review decisions, and video I/O. |
| Frozen comparison harness | [course_experiment.py](../src/course_experiment.py) | Scores matched triplets and measures uncached inference time. |

## 1.5 What is inherited and what this project adds

The motion-estimation backbone and pretrained weights come from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE), specifically the v4.26 implementation used in this repository. The project keeps three of its five flow stages, optionally prunes their channels, and fine-tunes them. The source of pretrained knowledge must remain explicit.

The project-specific implementation and studies include:

- A student with a new RGB refinement and predicted error-scale head, with full and cheaper head designs.
- Controlled training comparisons for reconstruction loss, teacher supervision, crop size, and augmentation.
- A temporal six-channel QC classifier, cost-weighted loss comparison, and validation-based confidence processing.
- Observable whole-pair routing rules with a local-motion guard.
- Candidate-risk and class-evidence vetoes for source preservation.
- Action-aware evaluation that scores the actual emitted fallback, alongside raw neural predictions.
- Explanation views and masking controls that test whether an attractive heatmap is useful.

These are an adaptation and experimental system built on existing methods. The evidence supports a measured speed/quality tradeoff for the slim student and a small synthetic preservation tradeoff for repair guards. It does not support claiming a new state-of-the-art interpolation backbone or a natural-test speedup from the router.

## 1.6 A five-image worked example

Suppose the decoded source sequence is `X0, X1, X2, X3, X4`, and QC suspects `X2` is a frozen copy of `X1`.

- The repair pass first keeps `K0=X0` and evaluates `X1` against `K0`.
- At position 2 it proposes `G(K1, X3)`, an estimate at the time of `X2`.
- If the required guards pass, that candidate becomes `K2`; otherwise `K2=X2` and the row is flagged.
- After all source decisions, the insertion pass emits `K0, G(K0,K1), K1, G(K1,K2), K2, …, K4`.

There are nine output images. A source repair and an inserted midpoint can both involve a call to `G`, but they solve different temporal gaps. Repair also depends on the accuracy of its neighboring images and on QC having identified a genuinely bad source frame.

**Key distinction to retain:** a review flag describes a decision about an image. It does not necessarily mean the image was replaced, rejected, or removed from the output.
