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

## Test sets (single `--final` evaluation, 2026-12-02)
The 8 worst frames per set are saved; 32 panels in total. Facts per frame: `results/explain/<split>.json`. The diagnoses
below cover the panels we looked at. The rest share the clip and cause noted.

| Set | Panel | PSNR (averaging) | Motion mean / p95 (px) | Decision | What went wrong | Likely cause | Concrete fix |
|---|---|---|---|---|---|---|---|
| Vimeo test_id | `vimeo_test/fail_05_idx2476.png` | 25.46 (21.70) | 62.9 / 66.3 | reject | The aeroplane is ghosted (two half-transparent copies). | **Very large motion** (63 px, about 6× the training median) in a camera-tracking shot: the flow never reaches the plane's true displacement. | Large-motion training data, or a 4th coarse flow block (the 1/8 scale we pruned). The policy correctly did not insert it. |
| Vimeo test_id | `vimeo_test/fail_08_idx3257.png` | 25.76 (20.37) | 1.6 / 9.9 | **insert (miss)** | The performer's fast hand/arm gesture is smeared. | **Fast articulated motion in a small region**. The uncertainty IS high on the arm, but the **frame mean** dilutes it (same mechanism as val #4). | A high-percentile decision statistic (e.g. the 99th percentile of b). |
| SNU-FILM Extreme | `snu/fail_01_idx372.png` | 14.42 (15.32) | 36.0 / 41.5 | reject | Strong error over the whole frame: fast forward camera motion through trees with dappled sunlight. | **Large camera motion plus high-frequency texture** (leaves, light patches) at 720p, beyond the training motion range. Worse than averaging. | Large-motion, high-resolution training data. The policy correctly refused it. |
| SNU-FILM Extreme | `snu/fail_03_idx410.png` | 15.66 (16.98) | 17.6 / 27.7 | **insert (miss)** | The prediction looks plausible, but every edge is slightly misplaced, so the error is everywhere. | A **fast global camera pan**: the flow is a few pixels off everywhere. Because both inputs agree locally, the per-pixel uncertainty stays low ("confidently wrong" about the global position). | Add a **flow-consistency check** (forward/backward or cycle consistency) as a second reject signal; the uncertainty head cannot see a global misalignment. |
| DAVIS test (all 8 worst) | `davis_test/fail_01_idx660.png` … `fail_08_idx642.png` | 11.8–13.6 (11.5–13.3) | 93–133 / 113–186 | all **reject** | The background is ghosted and the rider's helmet is duplicated. | One clip (a **camera tracking a motorbike**) has 100–130 px of background motion, about 10× the DAVIS median. All 8 worst frames come from it. | **Here the compression costs the most:** on the same 8 frames the teacher scores 16.0–21.5 dB against the student's 11.8–13.6 (`results/eval/teacher__davis_test.csv`). The teacher's pruned 1/8- and 1/2-scale flow blocks are what handle this motion range. Fix: keep a 1/8-scale block in the student. All 8 were correctly rejected with very high uncertainty (u 0.11–0.15, about 5× τ_reject). |
| Skip-frame (all 8 worst) | `skip/fail_03_idx608.png` and the others | 10.1–11.6 (10.6–11.7) | 164–270 / 304–383 | 7 reject, **1 only flagged** | Heavy ghosting of the whole background; the bike is duplicated. | The same motorbike clip at k = 3: **200+ px** motion. On idx 608, u is only 0.018 (below τ_reject): when motion far exceeds anything seen in training, the model can be confidently wrong. | Here the teacher fails as well (10.5–13.6 dB on the same frames), so this motion range is beyond the method itself, not just the compression. Add a **motion-magnitude rule**: refuse to insert when the predicted flow exceeds the training range (e.g. > 3× the 99th percentile on val). This cheap rule would have caught idx 608. |

**Overall:** among the 8 worst frames of each test set, the policy flagged or refused 87.5% (test_id), 87.5% (SNU),
100% (DAVIS) and 100% (skip). The two misses have clear, different mechanisms:
1. **Small severe regions diluted by the frame mean**, fixed by a high-percentile statistic.
2. **Global misalignment the per-pixel uncertainty cannot see**, fixed by a flow-consistency or motion-magnitude rule.

Neither fix was applied, because the thresholds were frozen on val before the test evaluation. Both are listed as future work.
