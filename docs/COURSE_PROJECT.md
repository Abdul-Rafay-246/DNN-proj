# Course project: cost-aware, explainable video frame generation

This is an experimental study with a working prototype. Its question is: **when should a constrained
video system spend computation, generate a frame, preserve an original, or ask an editor to review it?**
The application is an offline editing aid for a small newsroom. It does not reconstruct evidence of an
event, recover unreadable text, or authenticate footage. Editors retain the original video and decision log.

The course brief is `docs/AI341_DNN_Project F26.pdf`. The original trained model, experimental records and
test-set results are retained. New CPU experiments live under `results/course_cpu/`; they never overwrite
`docs/RESULTS.md`, the original calibration, or the original final-evaluation records.

## Stakeholders, priorities and conflicting targets

| Priority | Stakeholder and need | Measurable target | Conflict / evaluation |
|---|---|---|---|
| 1 | Editor: preserve valid source frames | Report clean-frame edit rate and harmful edit rate; veto any proposed repair that the model flags/rejects | Conservative vetoes leave more defects for a human; compare the original and guarded pipelines |
| 2 | Reviewer: know which inputs are unreliable | QC high-cost recall ≥90%, shifted macro-F1 ≥75%, ECE ≤0.10; show calibration and rejection coverage | High recall can produce false repairs; confidence under shift can be wrong |
| 3 | Editor: smoother motion without ghosting | Compare PSNR, SSIM and LPIPS with duplicate, averaging, classical flow, trained baseline and teacher; proposed routing loss ≤0.2 dB against the existing policy on natural validation | Rejecting a poor prediction can still be worse than inserting it; score actual fallback frames |
| 4 | Operator: affordable CPU processing | Proposed ≥15% fewer neural calls on a declared mixture containing still sections/cuts; measure latency on this CPU and resolution, not borrowed GPU figures | More gates add overhead and false cut detections can destroy useful motion |
| 5 | IT: limited model/memory budget | ≤25M parameters; report full/slim size and latency; restrict demo clip length | The current video pipeline buffers full clips; routing does not fix that memory limitation |

Targets are hypotheses to test, not promises. The original QC shifted macro-F1 is 73.4%, below its
75% target (`results/qc/qc_results_final.json`). That failure belongs in the report.
The course's suggested 100 ms latency is explicitly adjustable; hardware, thread count, input size,
timer scope and warm-up must accompany every latency claim.

## What already exists, and what was added

| Course phase | Existing evidence | Added / actionable work |
|---|---|---|
| Requirements/data | Vimeo clip-group split, locked SNU/DAVIS/skip sets, motion analysis | This ranked stakeholder specification and explicit historical/new-result separation |
| Trained baseline and 4 ablations ×3 seeds | `configs/student_base.yaml`, `scripts/run_all.py`, `results/ablations.md`, 15 saved training runs | `scripts/audit_course_project.py` checks the saved records; `scripts/visualize_new_run.py` exports figures and source tables |
| Comparisons | Duplicate, average, frozen RIFE, trained student | Bidirectional Farneback baseline in `src/baselines.py` and `src.evaluate`; CPU comparison with full/slim student and routing |
| Two efficiency strategies | Structured depth/channel pruning and knowledge distillation; width/slim variants; magnitude-pruning comparison | Explicit cheap-input routing, actual neural-call counts and measured quality/latency Pareto plot |
| Robustness/calibration | `src.robustness`, `src.uncertainty_eval`, `src.qc_eval`, saved reliability and shifted-set results | Reproducible synthetic stress fixtures with honest limitations; natural-validation mode for new routing |
| Explainability/failures | Flow, blend mask, predicted risk, QC Grad-CAM, moving/static shortcut analysis, 8 validation failure panels | CPU explanations for arbitrary images/videos, QC deletion/random-control diagnostic, difference-channel ablation and VFI input-tile sensitivity |
| Prototype/report/model card | Gradio, CLI, results and viva notes | Opt-in guarded policy, model card, report figure exporter and report outline below |

The supplied historical runs were produced on a different machine (see each `run_info.json`). They are
not claimed as newly rerun experiments on the i3. Training data and most training checkpoints are not
installed in this checkout. An evidence audit checks completeness, not authenticity or reproducibility
of results without their data. Earlier design notes are preserved in `results/archive/development_history.zip`
(member `NOTES_FOR_VIVA.md`); use effective saved run configs and `docs/RESULTS.md` for the final historical experiment.

## Baseline and training design

1. **Duplicate / average:** transparent zero-training lower references.
2. **Farneback half-flow warp:** classical motion baseline; approximate midpoint warping, no learned occlusion handling.
3. **Frozen Practical-RIFE v4.26:** literature/implementation reference and initialization source, not our invention.
4. **Trained baseline:** the teacher-initialized, structurally pruned student with the baseline training recipe.
5. **Final full and slim students:** trained models used for quality/cost comparison.
6. **Proposed routing:** the same frozen full student, with explicit computational/safety gates.

The four historical one-factor ablations change the reconstruction-loss recipe, distillation, crop size,
and augmentation. They run with seeds 0/1/2 and a common 1,500-iteration schedule. Turning off both output
and flow distillation is one conceptual factor; changing Charbonnier+census to L1 is one loss-recipe factor.
Inspect inherited configs before asserting that any other setting stayed fixed. The winning recipe is
chosen on validation, then trained for 5,000 iterations. Do not compare its longer training budget as
if it were another controlled ablation.

```bash
# GPU training environment + prepared data/teacher needed. Fifteen training runs; do not run casually on the i3.
python scripts/run_all.py ablations
python scripts/summarize_ablations.py 1500
python scripts/run_all.py final
python scripts/run_all.py widths
python scripts/run_all.py slim
```

Use the existing data-preparation instructions. The pinned full development requirements target Python
3.11+ and CUDA; the app requirements support CPU Python 3.10. Baseline training is transfer learning,
not training RIFE from scratch. Do not call inference repeats new training seeds.

## Proposed contribution: conservative, spatially guarded routing

The proposal is an engineering extension with a falsifiable quality/cost hypothesis, not a claim that
adaptive computation, optical flow, Grad-CAM, pruning or distillation is new.

For RGB endpoints A/B on [0,1], compute mean absolute pixel change globally and within an 8×8 grid.
Also compute total-variation distance between normalized 8×8×8 colour histograms.

1. Large global change **and** large histogram distance: hold the preceding endpoint and flag a likely cut.
2. Every tile below the static threshold: use an average, with zero neural calls.
3. Otherwise: invoke the unchanged full student and apply its original uncertainty thresholds.
4. For QC-requested original-frame repairs: use the full student across neighbours, but retain the original
   and flag it if the proposed repair is uncertain or lacks class-specific evidence. For a frozen label,
   verify a repeat between raw consecutive inputs: maximum tile change must be at most 0.001. For a
   glitch label, compute observed-to-candidate MAE on the exact QC crop/resize and divide by predicted
   mean Laplace scale on that region. A residual at most twice its expected error provides insufficient
   evidence for changing a source frame. These thresholds are declared heuristics, not calibrated tests.
   A repeat can be a genuinely still shot; verification does not prove a defect. Wrong repairs remain possible.

The tile maximum guards against a small moving object disappearing in the global mean. Signals,
routes and reasons are saved in CSV. A heuristic route has no learned uncertainty: `u` is blank, not a
fabricated zero or a probability. Rejects are scored as the duplicate frames the pipeline actually emits.

`configs/adaptive_cpu.json` is marked **experimental/unvalidated on natural footage**. Its thresholds
are declared starting values. Use only validation data to select them; save the selected config and hashes
before testing. The current global histogram gate can miss same-colour cuts and confuse lighting changes.
Equal endpoints do not prove no intervening motion (periodic motion is an unavoidable ambiguity).

Four additional routing ablations independently remove the static shortcut, replace the spatial guard
with a global mean, remove the cut veto, or remove uncertainty rejection. These are inference-policy
ablations and do not replace the required independent training-seed study.

## Run the new CPU study

```bash
source venv/bin/activate
# 33 cases = 11 conditions × 3 independently generated content seeds. New output directory required.
python -m src.course_experiment --output results/course_cpu/my_synthetic_run --threads 4 --seeds 0 1 2 --repeats 3

# After installing/preparing the natural validation split:
python -m src.course_experiment --split vimeo_val --n 30 --output results/course_cpu/my_natural_val --threads 4

# Original pipeline vs opt-in policy, on the same clip:
python -m src.pipeline videos/test.mp4 videos/test_guarded.mp4 --csv videos/test_guarded.csv --max_side 640 --threads 4 --policy configs/adaptive_cpu.json

# New classical baseline on validation (full evaluation requirements, including LPIPS, needed):
python -m src.evaluate --methods duplicate average farneback student:checkpoints/final_s0/best.pt --splits vimeo_val
```

Each run saves its arguments, policy/checkpoint/code hashes, software/device/thread metadata, per-pair
metrics and all timing repeats, per-seed means, mean ± **sample** SD, per-condition metrics, dominated
designs and a Pareto plot, and five worst adaptive-output panels. Model loading, video I/O and metric
computation are outside the timer. No gradients, retraining or LPIPS downloads are needed by the CPU suite.
Model/QC size reporting describes the VFI models only; full-pipeline QC/repair costs are separate.

The final saved smoke study is `results/course_cpu/synthetic_cpu_final_s012/report.md`. At 192×128 on this CPU,
its adaptive gate skipped 18.2% of neural calls and measured about 19.2 ms/pair versus 21.2 ms for the
original uncertainty policy. All nine nonstatic/noncut conditions have the same emitted predictions as
that policy. The global-only shortcut badly degraded the small-object fixture (about 35.7 vs 50.4 dB).
These are **synthetic development measurements**, not natural-video gains or an independent training study.
The classical flow baseline outperformed the neural student on several fixtures. Uncertainty rejection
hurt noise/JPEG quality: preserve that negative result. Aggregate PSNR is inflated by exact static matches
and the declared left-hold cut target; inspect per-condition scores and the Pareto plot that excludes both.

For natural validation mode, different data seeds select potentially overlapping validation subsets.
Their SD describes sampling variation, not independent trials or a confidence interval. For formal quality
comparisons, use disjoint video groups and paired clip-level differences/bootstrap intervals. Never tune
on a test split or use a random frame split that mixes adjacent frames across partitions.

## Explainability you can demonstrate

```bash
python -m src.explain_pair --video videos/test.mp4 --index 12 --max_side 320 --occlusion-grid 3 --output results/my_explanation
# Or: --frame0 left.png --frame1 right.png (in place of --video ... --index ...)
```

Open `explanation.png`, `sensitivity.png`, and `explanation.json`. Demonstrate which input's defect class
QC is explaining, where Grad-CAM places emphasis, how removing high-CAM pixels changes the class score
compared with an equal-area random control, and what removing the temporal-difference channels does.
A zero/negative faithfulness gap or all-zero CAM is a failed diagnostic to discuss, not conceal.

The interpolation explanation is different: flow shows where source pixels are sampled; the blend mask
shows their contribution; the uncertainty map estimates risk. The tile intervention map measures how
masking each input region changes the central generated region. It is output sensitivity, not ground-truth
error or a causal proof. All interventions create artificial inputs and can themselves cause distribution shift.

For at least five failures, use `results/failure_cases/README.md` and its validation panels. Distinguish
observed error from hypothesized cause. The new suite also saves failures, without inventing diagnoses.
The existing shortcut check compares the student and averaging on independently estimated static/moving
regions; `src.explain` requires prepared validation data and RAFT weights, while `src.explain_pair` does not.

The Gradio frame tab also has an **Explain the model's behavior** section with flow, blend mask,
QC Grad-CAM overlay and the deletion/random-control diagnostic.

## Evidence boundaries and final evaluation

The original final evaluation is already recorded in `results/final/DONE.json` and the locked-access log.
Do not delete that marker or reset locks. CPU development uses validation only. The original
shift findings are now known; do not present tuning motivated by those findings as untouched-test work.
Develop on natural validation only, freeze the extension and evaluate once on a new sealed sequence-level
test set under a declared protocol. A synthetic stress fixture is not that final shifted benchmark.

The 4 December 2026 natural-validation follow-up is recorded in
`results/course_cpu/vimeo_val_20261204/VALIDATION.md`: 781 triplets, 11 methods, no training.
The frozen midpoint candidate is `configs/adaptive_cpu_validated.json`. It matches existing-policy
outputs and skips no neural calls on this set, adding about 3.3% latency. Keep that negative cost
finding visible. `NEW_RUN.md` Section 10 provides the explicit frozen `vimeo_test --final` command;
this is a follow-up on the original known benchmark, not a new blind shifted test.
That follow-up is complete in `results/course_cpu/vimeo_test_frozen/TEST_RESULTS.md`:
3,782 triplets × 11 methods, no training or retuning. The full student scored 33.3771 dB,
slim 32.8314, Farneback 32.1137 and average 25.6068. Slim saved 25.4% CPU midpoint latency
for a 0.5457 dB loss. Adaptive routing matched existing-policy outputs and made no shortcuts,
adding 4.4% latency. All 91 duplicate fallbacks worsened reconstruction against raw neural
predictions; uncertainty/error association alone does not establish a useful rejection action.
The report pack is `results/report_figures/vimeo_test_complete/`, with fresh test plots and
explicitly separate historical/context sources. Repair evaluation and claims still require
the separate protocol below.

Evaluate the repair guard separately with known clean ground truth:

```bash
python -m src.repair_experiment --input videos/test.mp4 --reference videos/test_reference_2x.mp4 --manifest videos/test.json --output results/course_cpu/my_repair_comparison --threads 4
```

This compares the original pipeline, uncertainty veto alone, both repair guards with routing disabled,
and the full adaptive policy. It reports repair edit precision, defect edit recall, actual defect improvement,
clean-frame edits, harmful edits, output error, review rate and runtime, and saves videos and per-input CSVs.
Undefined metrics on clips with no defects are null. The reference has independent H.264 encoding error.
Do not interpret synthetic defect edit recall as real-world QC recall.

In the initial clean-demo development test (archived member `results/course_cpu/clean_demo_repairs/comparison.json` in
`results/archive/development_history.zip`), all
5 original automatic repairs were false/harmful edits among 72 valid inputs. The uncertainty-only veto
did not help. This negative result motivated the residual evidence guard; it is a development example,
not an untouched test of that new guard. In `results/course_cpu/clean_demo_final_guard/comparison.json`,
both repair guards reduced those harmful edits from 5 to 0 and lowered full-output MSE from 0.0001626
to 0.0001334 (about 18%), while increasing the input review rate from 61.1% to 68.1%.
This is one synthetic development clip, not a generalization claim. Validate on separate corruption seeds
and natural sequences before adopting the threshold. Neither an interpolation-only speedup nor a saliency
picture proves that QC repairs improve real video.

The first residual-only guard lost valid freeze repairs on seeds 10/11/12. That finding motivated the
class-specific repeat check. The fixed rule was then evaluated without further tuning on synthetic seeds
20/21/22 with motion speeds 0.7/1.1/1.4. It reduced harmful clean edits from 3/63 to 0/63, but improved only
3/9 real defects versus the original 6/9. The larger-motion case exposed the cost of conservative rejection.
This is a precision/recall trade-off, not a universal improvement. The original uncertainty thresholds
were calibrated for ordinary interpolation, not two-frame-gap repair; separate repair calibration is needed.
Full results and negative findings are in [the measured conclusions](../results/course_cpu/CONCLUSIONS.md).

## Report and viva outline (IEEE, maximum 12 pages)

1. Abstract/problem and three stakeholders; ranked conflicting targets (1 page).
2. Related work and ownership: RIFE, distillation/pruning, uncertainty, dynamic VFI and attribution (1 page).
3. Data provenance/licences, grouping/splits, leakage and shift analysis (1–1.5 pages).
4. Baseline/student, losses, training and four controlled ablations with 3 training seeds (2 pages).
5. Efficiency methods, proposed routing, cost/quality hypotheses and Pareto results (1.5 pages).
6. Robustness, calibration/reliability, rejection including fallback quality (1–1.5 pages).
7. Explanations, diagnostic failures, shortcuts and at least five concrete failure cases (1–1.5 pages).
8. Limitations, model card, operating-point justification, conclusion, contributions and references (remaining pages).

Before submission: reproduce/check the supplied historical evidence as resources allow; complete natural
validation and the frozen final extension evaluation; review the failure diagnoses; export the report figures;
write the report PDF and the team's real contribution statement. A runnable prototype is only one deliverable.

## Primary references

- Huang et al., [RIFE, ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136740608.pdf);
  [Practical-RIFE implementation](https://github.com/hzwer/Practical-RIFE). Cite the actual v4.26 implementation/weights as well as the paper.
- Selvaraju et al., [Grad-CAM, ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).
- [Dynamic Video Frame Interpolation with Integrated Difficulty Pre-Assessment](https://ieeexplore.ieee.org/abstract/document/10446457)
  and [Uncertainty-Guided Spatial Pruning Architecture for Efficient Frame Interpolation](https://arxiv.org/abs/2307.16555)
  show that adaptive/uncertainty-guided computation already has prior art. Our proposal is a measured CPU
  operating-policy extension, not a priority claim over this literature.
