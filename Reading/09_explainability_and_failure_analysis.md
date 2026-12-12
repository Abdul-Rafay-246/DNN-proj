# 9. Explanations, controls, failures, and meaningful next improvements

[Reading index](README.md) · Previous: [Evaluation](08_metrics_evaluation_and_findings.md) · Next: [Setup](10_setup_and_reproduction.md)

## 9.1 Four different questions an explanation can answer

| View | Question it helps answer | What it cannot certify |
|---|---|---|
| Motion field and blend mask | Where does generated content come from? | That the correspondence or visibility decision is correct |
| Predicted scale b | Where does the model expect error? | What caused the prediction, or the probability of a defect class |
| QC Grad-CAM | Which learned spatial features support this class score? | The quality of a generated midpoint or a causal defect annotation |
| Masking intervention | How does the output/score change when chosen input content is altered? | Behavior on natural, unaltered content outside the tested example |

An **attribution** associates an input region or internal feature with a prediction. A **risk estimate** predicts likely error. They are not the same object, even if both are displayed as heatmaps.

## 9.2 Flow and masks expose the image construction

The interpolator returns midpoint-to-left and midpoint-to-right displacement fields, warped endpoints, a sigmoid blend mask, the pre-refinement blend, and final RGB. These reveal whether motion seems coherent and which source dominates an occluded region.

A flow color image encodes direction and magnitude. Its colors are not semantic classes. A mask value near one favors the left warped source and near zero favors the right. A uniform mask is not automatically wrong on a symmetric visible region; inspect it together with warps, the target when available, and error maps.

A useful inspection sequence is endpoints → true midpoint if available → warped sources → mask → final prediction → absolute error. A plausible final image can hide inaccurate flow compensated by refinement, so individual intermediate views explain mechanisms rather than guarantee correctness.

## 9.3 QC Grad-CAM step by step

**Gradient-weighted Class Activation Mapping**, Grad-CAM, highlights spatial features whose activation supports a selected class score. The project hooks the final QC feature map, with **576 channels** and a **7×7 grid** for 224×224 input.

For target class c, let A_k be feature channel k and z_c the target logit. The procedure is:

1. Forward the six-channel input through QC.
2. Differentiate z_c with respect to each A_k.
3. Average those gradients over spatial positions to get channel weight α_k.
4. Compute `ReLU(sum_k α_k A_k)`.
5. Bilinearly upsample to the QC input size and divide by its maximum plus 1e−8.

ReLU retains positive support for that score. The coarse feature grid means fine pixel boundaries should not be overinterpreted. This is implemented in [attribution.py](../src/attribution.py); the original method is [Selvaraju et al.](https://arxiv.org/abs/1610.02391).

The explanation command targets the **predicted class of the second observed input**, not a generated midpoint. An input from a planted-glitch clip can be explained as compression if compression is what the classifier predicted. The filename is not a ground-truth explanation target.

![Existing pair explanation: endpoints, neural midpoint, scale, flow, mask, QC CAM, and overlay](../results/course_cpu/glitch_explanation/explanation.png)

This example was saved from a synthetic fixture. Its QC prediction was compression with probability about 0.446, close to glitch at 0.439 and below the application's confidence threshold. The heatmap must be read in that context.

## 9.4 A heatmap needs a control

The pair explanation script compares two interventions, each replacing **20% of current-frame pixels** with that frame's mean RGB:

- Highest Grad-CAM locations.
- A fixed random set using NumPy seed 0.

After masking, it **recomputes the temporal difference channels**, forwards QC again, and measures the drop in the original target-class probability. Define:

```text
faithfulness_gap = probability_drop(top_CAM) − probability_drop(random)
```

A positive gap supports this one-example localization under the chosen intervention. A negative gap means the selected top-CAM mask was less disruptive than the control; the diagnostic did not support the claimed localization.

The two saved CPU examples have gaps **−0.4472** and **−0.1758**. Both maps are nonzero, yet both fail this control. Random masking changes image statistics and the temporal input, so this is a limited diagnostic rather than a universal causal test. It should be reported, not omitted because the overlay looks plausible.

The script also zeros the three temporal difference channels. A large probability drop suggests dependence on that input, but creates an artificial input distribution. It cannot alone establish that the network learned the intended physical definition of a freeze or glitch.

Evidence: [demo explanation JSON](../results/course_cpu/demo_explanation/explanation.json) and [second explanation JSON](../results/course_cpu/glitch_explanation/explanation.json).

## 9.5 Interpolator input-tile sensitivity

The explanation command can partition both endpoint images into a grid and replace one corresponding tile in both endpoints with each image's mean RGB. For each intervention it runs interpolation and measures mean absolute RGB change in the **central output region**, from 25% to 75% along both axes.

Default `--occlusion-grid 4` means **16 intervention inferences**, in addition to other command work. A value of zero skips the sensitivity pass. Saved examples use smaller 3×3 and 2×2 grids; those are not the current default.

High sensitivity means that altering that tile affects central output pixels. It does not mean the original prediction was inaccurate, the tile was defective, or the masked variant is physically plausible. This is different from comparing output to a ground-truth target.

## 9.6 Is uncertainty merely an edge detector?

Edges and textures are often difficult to interpolate, so a scale map may correlate with gradients even without accurately modeling residual error. The archived uncertainty script compares pixel-scale rank correlation with both image gradient magnitude and true RGB error. It samples 2,000 pixels for up to 200 images using seed 0.

Compare those associations alongside reliability and sparsification. A useful error rank on Vimeo is not a calibrated bound under shift: observed/predicted error ratios rise substantially on harder domains. The three-model ensemble is an additional disagreement reference, but uses shorter-trained models and more inference, so it is not a free deployment-equivalent uncertainty replacement.

## 9.7 Failure mechanisms and what the evidence supports

| Failure or limitation | Observation / interpretation | Candidate improvement, not yet measured |
|---|---|---|
| Harmful duplicate rejection | All 91 rejected natural-test midpoints are worse than raw RGB | Preserve raw prediction and defer to review; select any alternative action on validation |
| Local motion diluted in global change | Global-only shortcut alters one test output and reduces quality | Keep spatial protection; study adaptive tiling on validation |
| Averaged risk hides local errors | Frame mean b can dilute a difficult small region | Study tile quantiles or top-k risk, then recalibrate thresholds |
| Compression distribution shift | Shift compression recall is only 0.2667 | Add codec-based training corruptions and validate on held-out codecs/settings |
| Ambiguous valid still frames | A true still shot and freeze can share repetition evidence | Add temporal context and explicitly evaluate valid stationary scenes |
| Weak CAM faithfulness control | Both saved CPU examples have negative masking gaps | Aggregate controls over fixed examples, multiple random masks, and target classes |
| Hard motion/occlusion | Larger temporal gaps lower reconstruction quality | Restore a removed flow scale or refine occlusion modeling, with a cost study |
| Full-video RAM pressure | Application buffers decoded and output frames | Implement a rolling buffer and incremental encoder; verify identical decisions |

The localized-risk and fallback ideas are meaningful innovations to investigate because they target measured failure modes. They are not outcomes already established by this repository. Test-driven design changes would require a fresh held-out assessment rather than retroactively improving the original test result.

## 9.8 A practical explanation checklist

For any figure, identify the exact input, whether it is observed or generated, the model/checkpoint, the target class or output region, the color scale, and how the example was selected. Report an intervention/control when available. Distinguish an error map using ground truth from a risk map available at deployment. State when a diagnosis is a hypothesis inferred from visual inspection.

Five worst-case panels are useful for discovering failure patterns but cannot estimate their prevalence. The fixed-index qualitative panels give a less cherry-picked baseline comparison, and aggregate tables/paired distributions establish how common the effects are.
