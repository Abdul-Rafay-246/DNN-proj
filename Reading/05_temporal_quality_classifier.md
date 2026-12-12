# 5. Temporal quality control: appearance, change, and confidence

[Reading index](README.md) · Previous: [Learning and compression](04_learning_and_compression.md) · Next: [Routing and repair](06_routing_repair_and_video_execution.md)

## 5.1 Why the interpolator is not also the defect classifier

The interpolator predicts missing pixels. QC answers a different question: what kind of defect, if any, does an **observed** image contain? The classifier predicts five classes in this fixed index order:

`0 clean, 1 frozen, 2 blur, 3 compression, 4 glitch`.

Frozen and glitch are the designated **high-cost classes**, because missed defects of these types matter to the repair/review policy. A high-cost label does not itself prove that replacing the frame is beneficial.

## 5.2 Six channels provide temporal evidence

With previous RGB `P` and current RGB `C`, both scaled to `[0,1]`, QC input is:

```text
X_QC = concatenate( (C−μ)/σ, |C−P|/σ )
μ    = [0.485, 0.456, 0.406]
σ    = [0.229, 0.224, 0.225]
```

This produces `6×224×224`. The first three channels describe current appearance. The next three describe magnitude of temporal change. Difference channels are divided by σ but are not mean-centered by μ.

For an exact repeated frame, difference channels are zero. They make a freeze observable even when the repeated image itself looks plausible. They cannot distinguish an invalid freeze from a genuinely static scene on their own. That ambiguity motivates a preservation-focused policy rather than unconditional editing.

Training and fixed evaluation use native 224×224 crops. Application inference uses a center crop when both sides are at least 224, otherwise it resizes both images to 224×224. The resize can change aspect ratio; the crop can miss off-center defects.

## 5.3 The backbone and its modifications

![Temporal QC: RGB and absolute difference, MobileNetV3-Small blocks, classifier and calibrated class confidence](assets/qc_architecture.svg)

The starting network is torchvision's ImageNet-pretrained **MobileNetV3-Small**, using `IMAGENET1K_V1`. A **backbone** is the main feature extractor; a **classification head** converts its representation into class scores.

Two modifications are made in [frame_qc.py](../src/models/frame_qc.py):

- Replace the first convolution's three input channels with six. Copy its RGB filters into both halves and multiply by 0.5.
- Replace the final classifier with a linear `1024→5` layer.

All layers are fine-tuned. This is not a frozen backbone with only a new classifier. The resulting network has **1,523,413 parameters**.

## 5.4 Reading a MobileNet block

An **inverted residual block** first expands channels with a 1×1 convolution, performs spatial filtering with a depthwise convolution, and projects back to a narrower output. The shortcut connects the narrow representations when stride is 1 and input/output channels match.

**Depthwise convolution** applies one spatial filter per channel rather than mixing all channels in that operation. Pointwise 1×1 convolutions perform channel mixing. This separates two kinds of work and can reduce arithmetic.

Some blocks use **squeeze-and-excitation (SE)**. Global average pooling summarizes each channel, small learned layers transform that summary, and HardSigmoid produces channel gates. The gates modulate which feature channels to emphasize; they are not human-labeled defect regions.

**HardSwish** is `x × ReLU6(x+3)/6`, a piecewise approximation used in this efficient backbone. **HardSigmoid** is `ReLU6(x+3)/6`. The table's RE means ReLU; HS means HardSwish. BatchNorm uses epsilon 0.001 and momentum 0.01.

| Stage | In | Kernel | Expanded | Out | Stride | SE | Activation | Output side |
|---|---:|---:|---:|---:|---:|---|---|---:|
| Stem | 6 | 3 | — | 16 | 2 | No | HS | 112 |
| IR1 | 16 | 3 | 16 | 16 | 2 | Yes | RE | 56 |
| IR2 | 16 | 3 | 72 | 24 | 2 | No | RE | 28 |
| IR3 | 24 | 3 | 88 | 24 | 1 | No | RE | 28 |
| IR4 | 24 | 5 | 96 | 40 | 2 | Yes | HS | 14 |
| IR5 | 40 | 5 | 240 | 40 | 1 | Yes | HS | 14 |
| IR6 | 40 | 5 | 240 | 40 | 1 | Yes | HS | 14 |
| IR7 | 40 | 5 | 120 | 48 | 1 | Yes | HS | 14 |
| IR8 | 48 | 5 | 144 | 48 | 1 | Yes | HS | 14 |
| IR9 | 48 | 5 | 288 | 96 | 2 | Yes | HS | 7 |
| IR10 | 96 | 5 | 576 | 96 | 1 | Yes | HS | 7 |
| IR11 | 96 | 5 | 576 | 96 | 1 | Yes | HS | 7 |
| Final 1×1 | 96 | 1 | — | 576 | 1 | No | HS | 7 |

After the last spatial map: global average pooling → 576 values → linear 576→1024 → HardSwish → Dropout(0.2) → linear 1024→5 logits. Spatial pooling summarizes each channel over the image. Dropout is used during training and disabled during inference.

This exact table is derived from the instantiated architecture audit, not inferred from the “Small” model name. See the [official constructor documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) for the upstream model; repository code and the recorded torchvision version determine this experiment's details.

## 5.5 The synthetic defect distributions

The source images are real Vimeo frames; defect labels are generated by [qc_data.py](../src/qc_data.py). Training classes are sampled uniformly, so balance holds in expectation. Fixed evaluation assigns `label=i mod 5`, giving exact class counts.

| Class | Training/ID corruption | Shift evaluation |
|---|---|---|
| Clean | Current image unchanged | SNU content unchanged |
| Frozen | Copy previous; roughly one-third add uniform integer noise −2…2, one-third JPEG quality 85…95, otherwise exact copy | Same corruption family on SNU content |
| Blur | Gaussian sigma sampled from 1.5…4.0 | Motion-blur line length 9…21, random angle 0…180° |
| Compression | JPEG quality integer 5…20 | Two-frame H.264 CRF 42…51 or H.265 CRF 38…47 encode/decode |
| Glitch | Randomly choose block corruption, channel shift, or horizontal tearing | Same family on SNU content |

Block corruption places 3…11 blocks, with sides at least eight pixels and below roughly one-third of the crop, filled with noise, constant color, or copied content. Channel shift rolls one channel horizontally by signed 4…15 pixels and vertically by −6…6. Tearing shifts 1…3 horizontal bands. These are implementation-specific synthetic artifacts; matching them well does not guarantee detection of every real glitch.

The shift codec operates on the short source pair before the crop, so it includes actual video-codec behavior rather than treating JPEG as a universal video compression model. Blur/compression change in both content and corruption mechanism; clean/frozen/glitch primarily change content.

## 5.6 Weighted cross-entropy and focal loss

Class weights are `[1,2,1,1,2]`. For true-class probability p and class weight w, CE uses `−w log(p)`. The batch objective divides the sum by the sum of the true-class weights.

Focal loss multiplies that term by `(1−p)^γ`, with **γ=2** and the same weighted normalization. Easy, high-confidence examples contribute less; difficult examples contribute relatively more. This mechanism can help some tasks, but is not guaranteed to improve this five-class synthetic task.

Both losses use AdamW, learning rate maximum **1e−3**, weight decay **1e−4**, batch **64**, **1,500 steps**, and FP32. OneCycleLR uses a **10% warm-up fraction**. Training processes 96,000 synthesized instances per run with eight data workers. The end-of-run model is saved as `best.pt`; the filename does not imply periodic best-checkpoint selection for QC.

CE and focal each have seeds 0/1/2. CE has higher validation mean macro-F1 (about 0.9927 versus 0.9900), so CE is selected. The predefined seed-0 member, `qc_ce_s0`, is used for calibration and final inference. It is not chosen as the best test seed.

## 5.7 Confidence, temperature, and acceptance

The network produces five logits z. Softmax turns them into class probabilities. A high maximum probability can be overconfident, so the saved validation workflow fits one positive scalar **temperature T** by minimizing validation negative log-likelihood:

```text
p = softmax(z / T)
T = 0.9161884188652039
```

Dividing by a positive common T preserves the largest-logit class. T below one sharpens probabilities; T above one softens them. Temperature is not a retraining of the backbone. It was fitted on validation and does not guarantee confidence reliability under shift. See [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) for the calibration method.

The saved confidence threshold is **0.664**, the lowest value on the evaluated grid that reaches at least **99.5% accepted validation accuracy**. Acceptance here means the highest class probability is at least this value. **Coverage** is the fraction accepted. Application action also depends on the predicted class and whether a following neighbor exists.

The threshold is not a guarantee of 99.5% test accuracy. Saved accepted accuracy is about **98.69%** on ID test and **81.92%** on shift. The calibration objective is NLL; the saved ECE is slightly worse after temperature scaling, which is possible because ECE is a different, bin-dependent metric.

## 5.8 The reproducibility caveat

Model/global seeds are 0/1/2, but training samples use `np.random.default_rng(None)`. That creates a fresh entropy-backed generator, bypassing the ordinary global NumPy/worker seed. The QC training corruption stream cannot be replayed exactly from the recorded seed alone.

Fixed validation/test generation does use `base_seed+i`: validation base 10,000, ID test 30,000, shift 20,000. Saved checkpoints and fixed evaluation support reproduction of inference evidence; they do not imply bit-identical QC retraining. [Guide 7](07_baselines_ablations_and_seeds.md) lists all random processes separately.
