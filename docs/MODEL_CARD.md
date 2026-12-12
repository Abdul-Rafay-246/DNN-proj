# Model card: trustworthy video interpolation and guarded repair

## Intended use and users

An offline editing assistant for a newsroom/editor: generate midpoint frames, identify potential frozen or
glitched inputs, and flag uncertain outputs for review. Retain source footage and logs. Output frames are
synthetic estimates; they do not establish what actually happened between recorded frames.
Not intended for evidentiary reconstruction, medical interpretation, identity recognition or restoring
unreadable text. No capability to verify facts or authenticity is claimed.

## Models and provenance

- Full VFI student: `checkpoints/final_s0/best.pt`, approximately 3.95M parameters. It inherits structurally
  pruned weights from Practical-RIFE v4.26 and is fine-tuned with reconstruction and teacher distillation.
  It is a derivative model, not an architecture invented from scratch.
- Slim VFI: `checkpoints/final_slim_w075_s0/best.pt`, approximately 2.27M parameters; a quality/cost alternative.
- QC: `checkpoints/qc_ce_s0/best.pt`, MobileNetV3-Small modified to accept current RGB plus temporal difference.
  Classes: clean, frozen, blur, compression, glitch. Confidence uses the saved temperature calibration.
- Experimental routing: `configs/adaptive_cpu.json`; no trained weights. Native-resolution tile differences,
  histogram cut gate, original VFI uncertainty policy, and an uncertain-repair veto. The midpoint-routing
  candidate is frozen after natural validation in `configs/adaptive_cpu_validated.json`. Repair guards
  remain experimental. It adds no model parameters but has measurable preprocessing overhead.

Practical-RIFE code is attributed under its MIT licence; inspect weights/data terms before redistribution.
Vimeo-90K came from a third-party mirror with unclear listed licence; original research terms and provenance
are documented in README. The new synthetic fixtures contain generated textures/shapes, no human subjects.

## Data and evaluation

Historical main training: a fixed subset of Vimeo-90K, validation held out by clip group, official test list
for in-distribution evaluation. Locked shifts: SNU-FILM Hard/Extreme, DAVIS held-out clips and skip-frame
triplets. See `data/LOCKED_SHIFT.txt`, `docs/RESULTS.md`, and `results/final/DONE.json` for the historical protocol.
Development notes record earlier DAVIS experiments and test exposure; keep those limitations visible.

Reported historical test-id PSNR is 33.40 dB versus averaging 25.61 and the frozen RIFE reference 33.47.
QC shifted macro-F1 is 0.734, below its target of 0.75, and calibration worsens under shift. These numbers
are supplied archived experiment results, not measurements newly repeated on the current CPU. Their
sources are `results/eval/summary.json` and `results/qc/qc_results_final.json`.

New measurements in `results/course_cpu/synthetic_cpu_final_s012/` are a synthetic development smoke study:
33 endpoint/midpoint triplets, 3 content seeds, 3 timing repeats, 192×128, CPU, 4 PyTorch threads.
Adaptive routing makes 0.818 neural calls/pair instead of 1.0, with about 19.2 vs 21.2 ms measured latency
against the existing policy. This excludes loading, file I/O, QC and repair. It establishes neither a
720p speed claim nor natural-video quality/calibration. See raw per-pair data and per-condition scores;
static/cut fixtures substantially inflate aggregate PSNR. Quality is measured on emitted fallback frames too.

Three content seeds and repeated inference are **not** three independent training runs. The historical
training ablations have separate 3-seed records.

Natural validation completed on 4 December 2026: all 781 Vimeo validation triplets at 448×256,
four source clip groups, CPU FP32, four threads. Raw full/slim students scored 34.0255/33.4439 dB;
Farnebäck scored 32.6224 dB. Adaptive and existing policies emitted identical pixels on all examples,
scoring 33.9479 dB. Neither shortcut triggered. On a shared 100-pair uncached timing sample (three
repeats), adaptive took 86.11 versus existing-policy 83.34 ms, so no natural-video CPU saving is
established. The retained candidate passes the 0.2 dB mean-loss budget but is not promoted as faster.
See `results/course_cpu/vimeo_val_20261204/VALIDATION.md` and its threshold-sensitivity table.
Natural source-frame repair is outside this triplet study; the validation set's four source groups
limit coverage.

The frozen follow-up on all 3,782 official Vimeo test triplets is now complete. Raw full/slim students
scored 33.3771/32.8314 dB, Farneback 32.1137 dB and averaging 25.6068 dB. Midpoint latency on the shared
100-pair CPU sample was 83.26/62.11/44.25/0.39 ms respectively. Slim saved 25.4% latency for a 0.5457 dB
loss. Adaptive routing emitted identical pixels to the existing policy on every triplet, scored
33.1643 dB, skipped zero neural calls and added 4.4% latency in this run (85.71 versus 82.11 ms).
The 91 duplicate fallbacks all scored below their raw neural counterparts. Uncertainty/error
correlation was strong (Pearson 0.904), which does not establish that rejection improves reconstruction.
No threshold, weight or implementation changes were selected using these results.

Test and validation triplet IDs are disjoint, but all four validation source groups also occur in
test. The saved 15,000-ID train pool has no identical test IDs; 73 inferred training source groups
also occur in test. Treat this as an official in-distribution follow-up, not a newly blind or
source-disjoint domain-shift test. Fresh midpoint results and the separate historical/context figure
sources are detailed in `results/course_cpu/vimeo_test_frozen/TEST_RESULTS.md`.

## Decision behavior and explanations

The original VFI head predicts a per-pixel Laplace scale. Its frame mean is compared with validation-chosen
flag/reject thresholds. A rejected interpolation emits a duplicate endpoint to preserve timing. Confidence
is not calibrated for arbitrary cartoons, degraded footage or scene cuts.
QC may propose replacing a frame from its neighbours. The experimental policy retains it for review
when that proposed replacement is flagged/rejected. It also requires class-specific evidence: a frozen
label must match an observed repeat (maximum tile change <=0.001); a glitch's observed-to-candidate
residual must exceed twice predicted MAE on the QC crop/resize. These thresholds require validation.
An observed repeat can be a still shot. Wrong repairs can remain, and weak defects can be missed.
Static/cut heuristics do not have learned uncertainty: their logged `u` is absent, not zero certainty.

On the clean development demo, the final guard eliminated 5 harmful edits among 72 valid inputs and
reduced whole-output MSE by about 18%. On three separate synthetic corruption seeds/speeds, it removed
3 harmful edits among 63 valid inputs but improved only 3/9 defects versus the original 6/9. This is a
preservation/recall trade-off, not a claim of overall superiority. Source: `results/course_cpu/CONCLUSIONS.md`.
The original interpolation uncertainty thresholds need separate validation for two-frame-gap repair.

`src.explain_pair` exports QC Grad-CAM, a deletion/random-control diagnostic, a difference-channel ablation,
VFI flow and source-blend maps, predicted risk, and tile-masking sensitivity. QC attribution describes the
second input's defect class, not the correctness of the generated midpoint. Saliency/sensitivity are
diagnostics with intervention artefacts, not proofs of causal reasoning or faithful reconstruction.

## Limitations and operating conditions

- Large motion, thin limbs, disocclusion, specular regions and repetitive patterns can produce ghosting.
- Changing numbers/new objects between endpoints are not recoverable reliably.
- Frame-mean uncertainty can miss small severe errors; blur/low light can lower predicted uncertainty.
- The spatial router can misclassify periodic motion as static or lighting changes as cuts. Default thresholds
  require validation. Uncertainty rejection reduced quality on some synthetic stress conditions.
- QC learned partly synthetic corruptions and can falsely repair clean cartoons. Measure clean preservation
  and harmful edit rate before adopting a policy for new domains.
- The pipeline reads and buffers the full clip, downsizes its longest side to 1280 by default, produces
  `2*N-1` frames at twice input FPS, assumes constant-rate input, and does not preserve audio.
- No GPU is required for the prototype/new CPU suite. Extensive retraining is intended for a supported
  free-tier/lab GPU environment, not a small laptop CPU. Long/high-resolution clips can exhaust RAM.

## Human oversight and release criteria

Keep experimental routing opt-in until validation meets the declared quality/cost and false-edit targets.
Review all flagged decisions, compare originals and generated footage, preserve edit provenance, and avoid
representing generated details as recorded facts. Freeze configuration/checkpoint hashes before final
evaluation. Reassess calibration, domain failures, runtime and memory for each new footage source.


## Data and software source details

Status: *to verify* means the licence or terms are checked when the item is downloaded, and this table is then updated.

| Item | Used for | Citation | Licence / terms |
|---|---|---|---|
| Practical-RIFE / RIFE (hzwer) | frozen teacher + reference | Huang et al., *Real-Time Intermediate Flow Estimation for Video Frame Interpolation*, ECCV 2022 | MIT (to verify for the chosen weights) |
| IFRNet | design inspiration for the student | Kong et al., *IFRNet: Intermediate Feature Refine Network for Efficient Frame Interpolation*, CVPR 2022 | MIT (to verify) |
| Vimeo-90K (triplet) | train / val / test_id | Xue et al., *Video Enhancement with Task-Oriented Flow* (TOFlow), IJCV 2019 | research use (original dataset terms apply); see the mirror note below |
| SNU-FILM | locked shifted test set | Choi et al., *Channel Attention Is All You Need for Video Frame Interpolation* (CAIN), AAAI 2020 | research use, to verify |
| DAVIS 2017 (fallback) | train data if Vimeo fails | Pont-Tuset et al., *The 2017 DAVIS Challenge on Video Object Segmentation*, arXiv 2017 | to verify |
| torchvision ImageNet weights | QC classifier backbone | Howard et al., *Searching for MobileNetV3*, ICCV 2019 | code BSD-3; weights per torchvision docs |
| imageio-ffmpeg 0.8.2 (bundles an FFmpeg build with libx264 / libx265) | real H.264/H.265 re-encodes for the QC shift test; video I/O in the app | imageio-ffmpeg (Klein et al.), FFmpeg project | wrapper BSD-2-Clause; the bundled FFmpeg binary includes GPL components (x264/x265). Used as a separate tool, not redistributed with our code |
| RAFT (torchvision `raft_large`, C_T_SKHT_V2) | motion statistics only (independent of our models) | Teed & Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, ECCV 2020 | BSD-3 (torchvision) |
| LPIPS | perceptual metric | Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018 | BSD-2-Clause |
| Laplace NLL / AUSE | uncertainty | Ilg et al., *Uncertainty Estimates and Multi-Hypotheses Networks for Optical Flow*, ECCV 2018 | paper |

**Vimeo-90K mirror.** The official server (data.csail.mit.edu) returned HTTP 403 to us, so the dataset was taken from
a third-party Kaggle re-upload of the full official triplet set:
https://www.kaggle.com/datasets/chenshu123/vimeo-triplet (version 1, `archive.zip`, 34.69 GB).
Kaggle lists its licence as "Unknown". The data is the original Vimeo-90K by Xue et al. (TOFlow, IJCV 2019), used under
the original research-use terms. We used the mirror only after it passed our integrity check
(`scripts/check_vimeo.py` → `results/data_checks/vimeo_integrity.txt`: official list lengths, all images 448×256,
no test ID in the train list). Training uses 15,000 train triplets sampled with `random.Random(0)` (the IDs are in
`results/data_checks/vimeo_train_subset_ids.txt`).
