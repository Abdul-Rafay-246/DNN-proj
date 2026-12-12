# 2. Data and experimental design

[Reading index](README.md) · Previous: [Problem](01_problem_and_system.md) · Next: [Interpolator architecture](03_interpolator_architecture.md)

## 2.1 What a triplet contains

A **triplet** is three images in time order: left endpoint, true middle image, right endpoint. The middle image is ground truth, meaning a recorded image against which a prediction can be compared. It is hidden from the interpolator's inputs. It is used by the training loss and evaluation metrics.

At the native Vimeo size, one image is `256 × 448 × 3` in height/width/channel order. A model input tensor changes that order to `B × 3 × 256 × 448`, divides uint8 values by 255, and uses floating-point values in `[0,1]`.

A triplet is not a video repair annotation. It tells us how well the model reconstructs a missing middle image; it does not label which source frames in an arbitrary video should be edited.

## 2.2 The data actually used

| Data | Actual role and size | Important qualification |
|---|---|---|
| Vimeo training subset | 14,219 training triplets | From a seed-0 sample of 15,000 official training-list IDs. |
| Vimeo validation | 781 triplets, four source groups | Used for recipe selection, checkpoint selection, risk thresholds, and frozen routing checks. |
| Official Vimeo test | 3,782 triplets, 78 source groups | Natural in-distribution reconstruction follow-up, with frozen weights/configuration. |
| SNU-FILM Hard/Extreme | 620 triplets in archived interpolation evaluation | Harder motion/content shift; teacher/student and uncertainty context evidence. |
| DAVIS test clips | 12 clips in the archived shift workflow | Earlier development exposure means this is supporting shift evidence. |
| DAVIS skipped-frame triplets | Same test scenes, temporal spacing `k=3` | Larger temporal separation, not independent new scenes. |
| QC validation / ID test | 1,000 synthetic examples each, 200 per class | Corruptions of real Vimeo content; labels are generated rather than naturally annotated. |
| QC SNU shift | 300 examples, 60 per class | SNU content plus shifted blur/video-codec corruption. |
| Synthetic routing fixtures | 11 conditions × three content seeds = 33 pairs | Known analytic target; designed diagnostics, not a natural-video benchmark. |
| Repair confirmation | Three 24-frame clips, seeds 20/21/22 | 63 clean input slots and nine planted defects in total. |

Sources: [dataset registry](../src/datasets.py), [Vimeo preparation](../scripts/prepare_vimeo.py), [QC generation](../src/qc_data.py), [saved test audit](../results/course_cpu/vimeo_test_frozen/test_inputs.json), and [methodology report](../docs/methodology_report.pdf).

## 2.3 Why the validation set is separate

Training updates weights. Validation lets us choose between recipes, select a checkpoint, and set thresholds. Test measures the selected system after those choices are fixed. Using test scores repeatedly to change thresholds would make the test part of development.

Vimeo IDs look like `00042/0371`. The first part is a source group. Nearby IDs in the same source group can contain related content, so splitting them arbitrarily can produce optimistic validation scores.

The preparation script uses Python seed 0 to sample 15,000 training IDs, shuffles their source groups, then adds whole groups to validation until it contains at least 5% of the sampled triplets. This produces 781 validation examples and 14,219 training examples. Training and validation groups are disjoint.

There is an important additional limit: the official Vimeo test is disjoint by **triplet ID**, but shares source groups with this sampled training/validation pool. All four validation groups and 73 inferred training groups occur among the 78 test groups. Consequently, call this an in-distribution, ID-disjoint evaluation. Do not call it a source-disjoint generalization test.

## 2.4 What “validation cache” means

A validation cache is the prepared on-disk representation of validation images and their triplet indices. It is **data**, not predicted images, hidden model states, or the optimizer's cache.

```text
data/processed/vimeo_val/
    frames.npy       # RGB uint8 image array
    triplets.npy     # rows of three image indices
    ids.json         # Vimeo identity of each triplet
    seqs.json        # source-group identities and counts
```

For Vimeo, every triplet stores three images in order. If triplet row 7 is `[21,22,23]`, the model receives `frames[21]` and `frames[23]`; `frames[22]` is its target. A cache copied without the matching identity files can still contain images, but loses useful provenance checks.

`CachedTriplets` opens `frames.npy` using a read-only **memory map**. A memory map exposes disk data as an array while letting the operating system load relevant pages on demand. It avoids copying the complete image array into each data worker. It does not make every part of the workflow memory-free: batches, predictions, metrics, and full-video buffers still allocate RAM.

The current CPU inference workflow needs validation/test caches and the saved weights, rather than the complete training dataset. The three Vimeo cache image arrays occupy approximately 13.67 GiB for training, 0.75 GiB for validation, and 3.64 GiB for test, excluding small metadata/header overhead. These are disk sizes, not requirements to hold every array in RAM.

## 2.5 How training examples change

Interpolation training draws the same crop from all three images, normally `256 × 256`. Under `augment=full` it also applies joint horizontal/vertical flips, endpoint reversal, and a rotation selected from 0/90/180/270 degrees. Endpoint reversal swaps left and right while retaining the same middle target. These transformations preserve the correspondence between the inputs and target.

The crop-size ablation uses `128 × 128`. The no-augmentation ablation removes the geometric/time transformations but retains random cropping. Calling it “no augmentation at all” would therefore be imprecise.

QC uses its own `224 × 224` native-resolution crops and joint horizontal flip, then applies a synthetic defect to the current image. It uses the previous and middle image of a triplet as a temporal pair. See [Guide 5](05_temporal_quality_classifier.md) for all corruption parameters.

## 2.6 Development, freezing, and the CPU follow-up

![Data and experiment stages: validation selects, frozen test measures, synthetic checks remain separate](assets/experiment_design.svg)

The new routing candidate was evaluated on all 781 validation triplets. The predeclared quality rule allowed at most a 0.2 dB mean PSNR loss relative to the existing policy. It was retained with identical emitted pixels and zero saved calls. Passing that quality budget did not establish a speed benefit.

The frozen JSON records model, implementation, calibration, validation-data, and result hashes. A hash is a content fingerprint: a different file normally produces a different value. The test harness checks the frozen identities before opening the test data. It requires `--final` and rejects changed candidate settings.

This is a frozen-policy **follow-up**: the older project's ID results were already known. It is not a newly blind test of every historical development decision. The new candidate was not modified using the follow-up test scores.

## 2.7 Synthetic data: useful controls and limited claims

The routing fixture generator includes static, very slow motion, translation, small object, rotation, occlusion, cut, noise, blur, low light, and JPEG conditions. A cut uses an explicitly chosen left-hold target; it is excluded from a general motion-quality headline because no physically unique midpoint exists between unrelated scenes.

The repair confirmation uses 320×180 video at six FPS, 24 frames per clip, seeds 20/21/22, and speeds 0.7/1.1/1.4. Each has frozen defects at indices 4 and 22 and a glitch at 13. Earlier seed-10–12 fixtures and a clean demo informed guard design; confirmation uses separate content seeds.

This makes known-clean versus planted-defect comparisons possible. It does not establish performance on natural defects from unknown cameras/codecs. Frames within a clip are correlated, so 63 clean slots do not represent 63 independent videos. Independently encoded clean references also introduce small codec differences, which matter when interpreting very small pixel changes.

## 2.8 What we would need for stronger generalization evidence

A future source-disjoint split would assign entire source videos across training, validation, and test, verify no source overlap, and repeat model selection within that design. A natural repair benchmark would add defect annotations and clean references where available, including valid still shots that must not be “repaired.” Neither has been completed in the saved workflow.
