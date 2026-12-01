# Failure cases

The worst frames by PSNR are mined automatically by `src/explain.py` (`results/explain/<split>.json` holds the facts).
Each panel shows I0, I1, ground truth, prediction, |error|, predicted uncertainty b, flow t→0 and the blend mask.
The diagnoses below were written by looking at each panel. "Decision" is what the val-chosen policy did with the frame.

## Vimeo val (development set; 300 sampled triplets; model = final student)

| # | Panel | PSNR (averaging) | Motion mean / p95 (px) | Decision | What went wrong | Likely cause | Concrete fix |
|---|---|---|---|---|---|---|---|
| 1 | `vimeo_val/fail_01_idx290.png` | 21.15 (20.71) | 6.5 / 14.2 | flag | A bright vertical stripe of the backdrop, next to the man's head, is badly wrong; the left edge gets a large, wrong flow (solid red). | **Repetitive texture** (striped backdrop) plus **disocclusion** behind the moving head: many stripe positions match equally well (aperture problem). | Train on more large-motion and repetitive-texture crops (e.g. Vimeo septuplet or X4K); add an occlusion-aware loss term on the mask. |
| 2 | `vimeo_val/fail_02_idx587.png` | 23.57 (22.63) | 2.6 / 19.7 | flag | Ghosting and doubled limbs on the girl's legs and the boy's hand. | **Fast non-rigid motion** of thin limbs (p95 20 px while the mean is small). The student lost the teacher's 1/8 and 1/2-scale flow blocks, which refine exactly these mid-size motions. | Keep a mid-scale block (4 instead of 3 blocks, a small cost); weight the loss towards high-motion pixels. |
| 3 | `vimeo_val/fail_03_idx254.png` | 24.48 (20.74) | 2.5 / 13.1 | flag | Errors on the moving arm, and a wrong flow band along the **animated lower-third graphic** at the bottom. | An overlay graphic that moves independently of the scene, plus arm motion. | Add synthetic overlays/graphics to training (like our HUD probe); treat static-position overlays as their own layer. |
| 4 | `vimeo_val/fail_04_idx58.png` | 25.03 (22.63) | 3.8 / 9.6 | **insert (miss)** | An animated on-screen dial changes its digits (9 → 12 → 14). The ground truth "12" exists in neither input, so the model produces a blurred mix. | **New content that cannot be interpolated** (a changing number / UI element). The uncertainty IS high on the dial, but the dial covers only a small area, so the **frame-mean u** stays below τ_flag. | Base the decision on a **high percentile of b** (e.g. the 99th) or on the area above a pixel threshold, not on the frame mean, so small severe regions are not diluted. Cheap to test on val. |
| 5 | `vimeo_val/fail_05_idx274.png` | 25.07 (21.85) | 2.3 / 9.1 | flag | Same scene as #3 (neighbouring clip): moving arm and the animated lower-third. | As #3. | As #3. |
| 6 | `vimeo_val/fail_06_idx273.png` | 25.25 (21.68) | 2.2 / 7.6 | flag | Same scene as #3. | As #3. | As #3. |
| 7 | `vimeo_val/fail_07_idx406.png` | 25.53 (19.24) | 7.1 / 16.6 | flag | Ghosting along the singer's outline and on the shiny jacket against the busy graffiti background. | **Body motion against a highly textured background**, and **specular highlights** on the leather jacket that move differently from the surface. | More training data with specular / non-Lambertian surfaces; a perceptual (LPIPS) loss term against blur at edges. |
| 8 | `vimeo_val/fail_08_idx647.png` | 25.63 (20.79) | 6.2 / 7.2 | **reject (not inserted)** | Hands and the microphone area are smeared; the vertical curtain folds make the background wrong in places. | **Fast hand motion** plus **repetitive high-contrast texture** (curtain). | As #1 and #2. The policy correctly refused to insert this frame. |

**Seen across all panels:** the blend mask has a fine **checkerboard pattern**. This is the classic artefact of
transposed-convolution upsampling, inherited from the teacher's IFBlocks. It is usually invisible in the output, but
it adds error at edges. Fix: replace `ConvTranspose2d` with resize + conv in the flow blocks (needs retraining).

**Policy:** 7 of these 8 worst frames were flagged or not inserted. The one miss (#4) motivates a better decision
statistic (a high percentile of b instead of the mean). We did NOT change the policy after seeing this, because
the threshold was frozen on val before mining. It is listed as future work.

Locked test sets (SNU-FILM, DAVIS, skip-frame): added after the single `--final` evaluation.
