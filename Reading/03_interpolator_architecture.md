# 3. The interpolator, from encoders to RGB output

[Reading index](README.md) · Previous: [Data](02_data_and_experiment_design.md) · Next: [Learning and compression](04_learning_and_compression.md)

## 3.1 The computation we want

Given endpoint RGB images `I_L` and `I_R`, predict the middle image `Î_M`. This model always uses time `t=0.5`. Its training does not establish arbitrary-time interpolation.

The student first estimates where midpoint pixels should sample the endpoints. It combines the sampled images with a learned mask and applies a learned RGB correction. It also predicts how much error to expect at each pixel.

![Student architecture, with shared endpoint encoder, three flow stages, warps, blend, and refinement](assets/student_architecture.svg)

The source is [student.py](../src/models/student.py); the inherited blocks are defined in [teacher.py](../src/models/teacher.py). Exact counts and example shapes are recorded in [architecture_audit.json](../docs/methodology_assets/architecture_audit.json).

## 3.2 What an encoder is doing here

An **encoder** transforms raw image channels into learned feature channels. A feature channel is a spatial array of responses that can represent edges, textures, or other useful patterns. It remains learned computation rather than a manually named object detector.

Here the endpoint encoder is a small CNN that returns **four full-resolution feature channels per image**. Its internal downsampling enlarges the context used for a response and reduces intermediate computation; a final upsampling layer restores the spatial grid. “Encoder” does not imply that the final representation must remain low resolution.

Both endpoints use the **same weights**. Sharing avoids learning two unrelated feature extractors for the same kind of RGB image and reduces parameter count. The encoder is initialized from the teacher and fine-tuned with the student.

| Layer | Channels | Kernel / stride / padding | Output size for 256×448 input |
|---|---|---|---|
| Conv + LeakyReLU(0.2) | 3→16 | 3 / 2 / 1 | 16×128×224 |
| Conv + LeakyReLU(0.2) | 16→16 | 3 / 1 / 1 | 16×128×224 |
| Conv + LeakyReLU(0.2) | 16→16 | 3 / 1 / 1 | 16×128×224 |
| Transposed convolution | 16→4 | 4 / 2 / 1 | 4×256×448 |

A **transposed convolution** is a learned spatial upsampling operation. It is not the mathematical inverse of the preceding convolutions. This encoder has 6,116 trainable parameters.

## 3.3 Optical flow: where to sample

**Optical flow** is a two-dimensional displacement field. Each location has a horizontal and vertical displacement. In this project the network predicts **midpoint-to-source flow**:

```text
F = [ F_M→L_x, F_M→L_y, F_M→R_x, F_M→R_y ]
```

The field has four channels because there are two source images, each needing two coordinates. Values are measured in pixels on the padded full-resolution grid.

For a midpoint pixel at `(x,y)`, the left warp samples the left image at `(x+F_x,y+F_y)`. This is a **backward warp**: each output pixel asks where to obtain its color in the source. It avoids leaving holes from pushing source pixels forward.

Example: a feature is at x=10 in the left image and x=14 in the right. At midpoint x=12, the desired sampling offsets are −2 into the left and +2 into the right. Positive left-to-right motion therefore does not mean every predicted flow channel should be positive.

The implementation uses bilinear sampling, so a noninteger coordinate combines its four neighboring pixels. Samples beyond the image copy the border value. Pixel offsets are normalized to the `grid_sample` coordinate range using `2/(W−1)` and `2/(H−1)`, with `align_corners=True`. These coordinate conventions must agree with the inherited weights.

## 3.4 Why coarse-to-fine stages help

Large apparent motion is easier to relate on a smaller grid: a 32-pixel shift becomes two pixels after a 16-fold reduction. A coarse stage establishes a broad displacement; later stages refine it using already aligned images and features.

The teacher has five flow blocks at scales `16,8,4,2,1`, with widths `192,128,96,64,32`. The student retains teacher blocks **0,2,4**, at scales **16,4,1**, with original widths **192,96,32**. Retaining a stage preserves its original processing scale. It does not mean consecutive teacher blocks were copied without change.

Each later student stage adds a correction to the previous flow. Mask logits and eight latent feature channels are replaced by the current stage output. A **logit** is the unconstrained value used before a sigmoid or softmax; a **latent feature** is an internal learned representation passed between stages.

## 3.5 What one IFBlock contains

![IFBlock structure: resize, optional prior flow, two downsampling convolutions, eight residual units, learned upsampling and output split](assets/ifblock.svg)

An IFBlock is an intermediate-flow estimation block. At stage scale `s`, it first resizes the input by `1/s`. If a prior flow exists, it resizes that flow and divides its displacement by `s` to keep coordinates consistent, then appends it to the channels.

| Operation | Exact implementation |
|---|---|
| First downsampling layer | 3×3 Conv, input channels→C/2, stride 2, padding 1, LeakyReLU(0.2) |
| Second downsampling layer | 3×3 Conv, C/2→C, stride 2, padding 1, LeakyReLU(0.2) |
| Body | Eight residual units, each one 3×3 C→C convolution with learned per-channel scale β |
| Residual-unit formula | `x ← LeakyReLU(x + β ⊙ Conv(x))` |
| Learned upsampling | Transposed Conv C→52, kernel 4, stride 2, padding 1 |
| Pixel shuffle | Factor 2: rearrange 52 channels into 13 channels with doubled height/width |
| Restore stage grid | Bilinear resize by s; multiply flow displacements by s |
| Output split | Four flow channels, one mask logit, eight latent channels |

A **residual connection** adds the input to a learned change, so the unit can preserve existing information. β is a learned scale for each channel. **Pixel shuffle** rearranges channel entries into spatial positions: 52=13×2² channels become 13 channels at twice the side length, without a separate convolution in that rearrangement.

### Channel accounting

- Stage 0: two RGB images (6), endpoint features (8), and timestep (1) = **15 channels**.
- Stages 1 and 2 before appending flow: warped RGB (6), warped endpoint features (8), time (1), previous mask logit (1), previous latent features (8) = **24 channels**.
- The IFBlock appends the prior four-channel flow, producing **28 channels** for its first convolution.

### Spatial accounting for the full student

Batch dimension is omitted below. Inputs have already been padded to 256×448, which is divisible by 64.

| Stage | Scale | Resized grid | Body tensor | Stage output after restoring full size |
|---|---:|---|---|---|
| 0 | 16 | 16×28 | 192×4×7 | 13×256×448 |
| 1 | 4 | 64×112 | 96×16×28 | 13×256×448 |
| 2 | 1 | 256×448 | 32×64×112 | 13×256×448 |

Scale is not the final output resolution. Every stage's flow, mask logit, and latent features are restored to the padded full grid before the next stage uses them.

## 3.6 Blend mask and occlusion

An **occlusion** occurs when content is visible in one endpoint but hidden in the other. Simply averaging aligned images can still mix visible content with an incorrect source. A learned mask gives the model spatial control over which warped endpoint to trust.

Let `a` be the final mask logit and `m=sigmoid(a)`. Then:

```text
W_L = warp(I_L, F_M→L)
W_R = warp(I_R, F_M→R)
J   = m ⊙ W_L + (1−m) ⊙ W_R
```

`m≈1` favors the left warp; `m≈0` favors the right. A mask is a blending weight, not a segmentation annotation or a calibrated probability that a source is correct. It can also compensate for imperfect motion.

## 3.7 The new refinement and error-scale head

The head receives **17 channels**: raw endpoints (6), final warped endpoints (6), sigmoid blend mask (1), and final flow (4). It predicts an RGB residual `r` and one log-scale channel `ℓ`:

```text
Î_M = clamp(J + r, 0, 1)
ℓ   = clamp(raw_log_scale, −10, 3)
b   = exp(ℓ)
u   = mean(b over the cropped image)
```

An **RGB residual** is a correction added to an existing estimate. `b` is a learned expected-error scale in normalized image units; `u` summarizes it across the frame. Neither is a defect-class probability. The next guide explains the loss that teaches this interpretation.

| Property | Full head | Slim head |
|---|---|---|
| Down path | Conv 17→32, 3×3, stride 2 | Conv 17→16 then 16→16, both 3×3, stride 2 |
| Working resolution | H′/2 × W′/2 | H′/4 × W′/4 |
| Body | Three ResConv(32) | Two ResConv(16) |
| Up path | Transposed Conv 32→4, kernel 4, stride 2, padding 1 | Transposed Conv 16→4, kernel 8, stride 4, padding 2 |
| Parameters | 34,820 | 13,556 |
| Approximate head GFLOPs at 448×256 | 1.98 | 0.30 |

The final output weights and biases start at zero. Initially, `r=0`, `ℓ=0`, and `b=1`. RGB therefore starts from the inherited **student** blend, which need not equal the five-stage teacher output. The head is a large fraction of spatial compute despite having few parameters; parameter count alone cannot predict latency.

## 3.8 Sizes, padding, and returned values

Student inputs are replicate-padded on the bottom and right to dimensions divisible by **64**. This lets the scale-16 stage perform its further 4× internal downsampling consistently. All outputs are cropped back to the original input dimensions. Risk averages exclude the padding.

The returned dictionary contains `pred`, `merged`, `flow`, three-stage `flows`, `mask`, `warped0`, `warped1`, and `log_b`. The stored `uncertainty` constructor option currently does not eliminate the scale output branch.

## 3.9 Complete model inventory

| Model/head | Width multiplier | Flow widths | Parameters |
|---|---:|---|---:|
| Teacher | — | 192/128/96/64/32 | 5,664,776 |
| Full | 1.00 | 192/96/32 | 3,945,476 |
| Full | 0.75 | 144/72/24 | 2,293,732 |
| Full | 0.50 | 96/48/16 | 1,092,420 |
| Slim | 1.00 | 192/96/32 | 3,924,212 |
| Slim | 0.75 | 144/72/24 | 2,272,468 |
| Slim | 0.50 | 96/48/16 | 1,071,156 |

The CPU comparison uses full width 1.0 and slim width 0.75. Both the width and head change in that comparison. A matched-width comparison is needed to isolate the head, and such archived GPU measurements are discussed in [Guide 8](08_metrics_evaluation_and_findings.md).
