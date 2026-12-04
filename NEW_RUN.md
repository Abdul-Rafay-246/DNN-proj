# New full run: training, comparisons, explanations and report figures

This guide describes the current implementation as of 4 December 2026. Run commands
from the project root with the intended virtual environment activated. The commands
are instructions for you to execute; writing this guide did not launch training.

**Local validation completed:** `results/course_cpu/vimeo_val_20261204/VALIDATION.md`.
All 781 triplets × 11 methods were scored at 448×256; elapsed experiment time was
8 minutes 15 seconds, including 100-pair uncached timing with three repeats.
The retained candidate is `configs/adaptive_cpu_validated.json`. Adaptive routing
matched existing-policy quality but skipped zero calls and added about 3.3% latency
on this validation set. No new training or test evaluation was performed.
**Frozen test comparison also completed:**
`results/course_cpu/vimeo_test_frozen/TEST_RESULTS.md`. All 3,782 triplets × 11
methods were scored, with the same 100-pair uncached timing protocol. Evaluation
took **27 minutes 56 seconds**. Full/slim/Farneback PSNR was 33.3771/32.8314/32.1137 dB.
The slim model reduced measured midpoint latency by 25.4% versus the full raw student
for a 0.5457 dB loss. Adaptive routing matched the existing policy at 33.1643 dB,
skipped zero calls and added 4.4% latency in this run. All 91 duplicate fallbacks
scored below their corresponding raw neural predictions. No settings were retuned.

The completed figure pack is `results/report_figures/vimeo_test_complete/`: 26
PNG/PDF pairs, captions and numeric tables. Thirteen figures analyze fresh midpoint
test measurements, five show fixed-index qualitative comparisons, and eight show
explicitly identified earlier training/QC/efficiency/synthetic-repair evidence.
Section 10 records the test and export commands; the completed directories already
exist, so those commands refuse to overwrite them.

## Recommended fastest path: reuse the completed team experiments

**You do not need to rerun the GPU training to use your teammate's existing team
results.** The fresh-training instructions later in this file are optional reproduction
instructions, not a prerequisite for the new comparison or the course submission.

The local checkout already contains:

| Existing experiment | Saved evidence |
|---|---|
| Baseline + four controlled ablations | Five recipes × seeds 0/1/2 = 15 completed 1,500-step runs, configs, logs and per-image validation results. |
| Final and efficiency variants | Six completed 5,000-step runs, with seed 0 for each model. |
| QC loss comparison | Weighted CE and focal × seeds 0/1/2 = six completed runs. |
| Natural ID and shifted evaluation | Saved Vimeo, SNU-FILM, DAVIS and skip-frame results. |
| Efficiency | Pruning, distillation, slim/width variants, profiling and Pareto records. |
| Robustness/explanations | Calibration, rejection, corruption studies, Grad-CAM and eight failure panels per evaluated set. |

All 15 ablation metrics can be matched to their per-image validation CSVs. There is a
historical naming issue: seed-0 runs were renamed from the schedule check. Their correct
CSVs are `results/eval/student_sched1500_<original_recipe>_s0__vimeo_val.csv`, with
`student_base` as the original baseline recipe name. The shorter seed-0 filenames
contain earlier 300-step results and should not be used for the 1,500-step table.
The current audit resolves these aliases and checks PSNR, SSIM and LPIPS means without
overwriting historical records. Seeds 1/2 use their ordinary filenames.

Recorded timing on the original RTX 5060 Laptop GPU totals about **47 minutes for the
15 ablations**, **51 minutes for the six final/efficiency trainings**, and **22 minutes
for the six QC trainings**: about **120 minutes across the 27 core runs**. The full
student records 8.47 training minutes. These are saved timer scopes, not the total
wall-clock workflow or a speed promise for other hardware. A remembered nine-hour
session may include downloads, setup, failed attempts, profiling and evaluation;
the records do not establish its exact breakdown.

The shortest useful remaining workflow is:

1. Run `python scripts/audit_course_project.py` to verify and inspect the existing
   ablations. Keep their saved configs and seed identities. No GPU is required.
2. Reuse the trained full/slim/QC deployment models. Ask your teammate to preserve the
   other training checkpoints offline; most are absent from this checkout, although
   their configs, metrics and logs are present. Missing archived checkpoints do not
   erase the recorded experiments, but limit immediate re-evaluation of those models.
3. The supplied `vimeo_val` cache contains 781 triplets at 448×256 (about 0.8 GB).
   The full validation command in Section 6 scores every triplet once. The training
   dataset is not needed for frozen-model validation. Keep `vimeo_test` for the later
   final comparison in Section 10.
4. Use Sections 6–8 for CPU routing, repair and explanation work. Develop routing
   settings on validation only, then use the frozen final command in Section 10.
   Synthetic checks alone are preliminary; triplet scoring does not evaluate repairs.
5. Export report figures with Section 9. Existing-record previews are in
   `results/report_figures/preview_existing_evidence/`; these plots do not represent
   newly rerun training. The original natural baseline archive lacks Farnebäck results,
   so obtain those by inference if including that baseline in the natural comparison.
6. Finish the report, model card, stakeholder trade-offs, failure diagnoses and viva
   preparation. The brief does not require inventing a new neural architecture or
   beating RIFE. The adaptive policy can remain an explicitly preliminary extension;
   the original trained study supplies the required seeded ablations and optimization.

For the core project, present the original frozen final test results. Do not retune on
them or clear the final marker. The new adaptive candidate now has natural validation
and a completed frozen follow-up test comparison. Keep its negative cost/rejection
findings separate from documenting the already completed original training study.

## 1. What needs a GPU?

**Yes: use a CUDA GPU for a fresh full training reproduction.** The current training,
uncertainty, robustness and efficiency scripts contain CUDA-specific operations.
Installing a CPU build of PyTorch does not make those scripts CPU-ready.

The new routing comparison, repair comparison, standalone explanations, video CLI,
tests and report-figure exporter run on CPU. The routing and repair experiment runners
explicitly select CPU, even when launched inside a CUDA environment. To claim laptop
latency, run them on the laptop: CPU timing on a GPU server is a different measurement.

| Stage | What varies | Default number of training runs | Device |
|---|---|---:|---|
| VFI baseline + four training ablations | 5 recipes × training seeds 0/1/2 | 15 | CUDA GPU |
| Selected final full student | Selected recipe, 5,000 iterations, seed 0 | 1 | CUDA GPU |
| Narrower full students | Widths 0.75 and 0.5, seed 0 | 2 | CUDA GPU |
| Slim-head students | Widths 1.0/0.75/0.5, seed 0 | 3 | CUDA GPU |
| QC loss comparison | Weighted CE versus focal × seeds 0/1/2 | 6 | CUDA GPU |
| Efficiency study | Benchmarks plus two magnitude-pruning fine-tunes | 2 extra fine-tunes | GPU + CPU profiling |
| New routing study | Frozen models, 3 content seeds, 3 timing repeats | 0 | CPU |
| New repair study | Four policies on each known-corruption clip | 0 | CPU |

The five ordinary training stages total **27 training runs**, plus the two
magnitude-pruning fine-tunes if the efficiency stage is included. Final/width/slim
variants currently use only seed 0; do not describe them as three-seed experiments.
The uncertainty ensemble reuses the three 1,500-step `abl_loss_l1_s*` models, not
three independently trained 5,000-step final models.

## 2. Baselines: what existed and what was added

Only **one new independent interpolation baseline** was added: **bidirectional
Farnebäck optical flow**. It estimates classical flow, approximately warps both
endpoints halfway and averages them. It needs no training. It has no learned
occlusion handling and is an approximate midpoint construction.

Duplicate, average, the frozen Practical-RIFE teacher, the trained baseline and
full/slim students already existed. The new runner puts them into a clearer policy
comparison, with these exact method identifiers:

| Method | What is evaluated |
|---|---|
| `duplicate` | Hold the preceding endpoint. |
| `average` | Average both endpoints without motion alignment. |
| `farneback` | New classical-flow reference. |
| `student` | Full student prediction, always emitted; no rejection fallback. |
| `slim` | Slim student prediction, always emitted. |
| `student_policy` | Existing full student with saved uncertainty thresholds and duplicate fallback. |
| `adaptive` | Proposed static/cut dispatch plus the existing neural uncertainty policy. |
| `no_static` | Adaptive policy with the static shortcut disabled. |
| `global_only` | Static detection uses global mean rather than the maximum tile change. |
| `no_cut` | Adaptive policy with the cut guard disabled. |
| `no_uncertainty` | Neural predictions are emitted without uncertainty rejection; cut handling remains. |

The last four are **policy ablations**, not four newly trained models. The proposed
policy does not train an additional neural network. It skips neural calls for nearly
static pairs and likely cuts, and can veto QC-requested repairs using uncertainty and
class-specific evidence. Repair vetoes are tested by the separate repair experiment;
the pair-only routing study does not exercise original-frame QC/repair.

The CPU runner has 11 methods above and **does not load the teacher**. Use the general
evaluator below to include the teacher in natural-video comparisons.

## 3. Prepare the GPU environment and data

Use Python 3.11+ for the full pinned development requirements. The existing configs
request BF16 for VFI training, so use a GPU/environment supporting that setting.

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install huggingface_hub
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

`huggingface_hub` is needed by the existing teacher downloader; it is not explicitly
listed in `requirements.txt`. The CUDA check should succeed before starting training.
Do not install the CPU-only `requirements-app.txt` into this GPU environment afterward.
For laptop-only inference/plots, the app requirements and existing `venv` are sufficient.

The shipped deployment checkpoints alone are **not enough to retrain**. You need:

- Prepared Vimeo caches under `data/processed/vimeo_train/`, `vimeo_val/`, `vimeo_test/`.
  Each contains `frames.npy`, `triplets.npy` and split metadata.
- Teacher weights at
  `data/raw/rife/extracted/RIFEv4.26_0921/flownet.pkl`.
- For the original natural shift study: prepared DAVIS/skip data, SNU-FILM frames and
  the existing matching `data/LOCKED_SHIFT.txt` hashes.
- Access to pretrained QC/MobileNet, LPIPS/AlexNet and RAFT weights on first use,
  or already populated framework caches.

For a downloaded **subset** Vimeo archive:

```bash
python scripts/check_vimeo.py data/raw/vimeo/vimeo_triplet_subset.zip --subset
python scripts/prepare_vimeo.py data/raw/vimeo/vimeo_triplet_subset.zip
python scripts/download_data.py rife
```

For a **full** archive, replace the archive path and omit `--subset`. Preparation
selects the fixed 15,000-triplet subset, then reserves validation by clip group.
Do not recreate caches over a dataset already in active use. Vimeo is a separate
download; `download_data.py` does not fetch it.

For DAVIS/SNU preparation when those data are absent, the existing helpers are:

```bash
python scripts/download_data.py davis
python scripts/prepare_davis.py
python scripts/download_data.py snufilm
python scripts/build_skip_set.py
```

The SNU HTTP-range fallback is `scripts/fetch_snufilm_ranges.py`. Remote availability
is external to the project. Existing locked sets must match their saved hashes;
do not replace their lock file merely to accept different data. New held-out datasets
need a separately specified split/protocol before training or threshold selection.

## 4. Create a genuinely fresh training workspace

**Important:** `scripts/run_all.py` skips any run whose
`results/runs/<name>/metrics.json` contains `"finished": true`. Training also resumes
from `checkpoints/<name>/last.pt`. A checkout containing archived completed logs can
therefore print `skip` for every run without training anything.

Use a separate workspace with fresh training outputs. The following optional setup
copies code/configs, shares your already prepared data by symlink, and preserves any
existing final-evaluation marker. It leaves the original project/results untouched.
Run it from the original project root **after data preparation**. Change the destination
name if that directory already exists.

```bash
python - <<'PY'
from pathlib import Path
import shutil

source = Path.cwd()
destination = source.parent / "DNN-proj-training-rerun"
if destination.exists():
    raise SystemExit(f"Destination exists: {destination}; choose a new name")
destination.mkdir()
for name in ("src", "scripts", "configs", "tests"):
    shutil.copytree(source / name, destination / name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for name in ("app.py", "requirements.txt", "requirements-app.txt", "NEW_RUN.md"):
    shutil.copy2(source / name, destination / name)
(destination / "data").symlink_to(source / "data", target_is_directory=True)
(destination / "results/figures").mkdir(parents=True)
marker = source / "results/final/DONE.json"
if marker.exists():
    (destination / "results/final").mkdir(parents=True)
    shutil.copy2(marker, destination / "results/final/DONE.json")
print(destination)
PY
cd ../DNN-proj-training-rerun
```

Your activated Python environment remains active after `cd`. The new workspace starts
without old training metrics/checkpoints. Shared data must be treated as read-only;
do not rebuild caches or locks from the rerun workspace. Scripts record `no-git` for
commit provenance in this code-only copy; report manifests still record input/code hashes.
Maintain a record of which source version you copied.

The original final marker is preserved deliberately. Repeating training does not make
previously inspected benchmarks untouched again. Some report-completeness audit checks
will be missing in this minimal copy because it does not copy the information documents.

## 5. Run the seeded training study on the GPU

### A. Natural-video reference methods on validation

```bash
python -m src.evaluate --splits vimeo_val \
  --methods duplicate average farneback teacher
```

This produces per-triplet PSNR/SSIM/LPIPS CSVs and `results/eval/summary.json`.
Farnebäck itself uses CPU even when evaluation/model metrics use CUDA. These
references are deterministic and have no training seeds.

### B. Baseline plus four ablations, each with seeds 0/1/2

```bash
python scripts/run_all.py ablations
python scripts/summarize_ablations.py 1500
```

The five recipes are baseline, L1/no-census, no distillation, 128px crops and no
augmentation. Each uses 1,500 iterations. Outputs are
`results/runs/<recipe>_s<seed>/`, `checkpoints/<recipe>_s<seed>/`,
`results/ablations_runs.csv`, `results/ablations.md` and
`results/figures/ablations_psnr.png`.

**Inspect the validation winner before proceeding.** `configs/student_final.yaml`
currently inherits `abl_loss_l1.yaml`, the historical winner. This selection is not
updated automatically by `summarize_ablations.py`. If the fresh validation study
selects a different recipe, deliberately update that inheritance and document the
choice before running final/width/slim stages. Do not choose using test performance.

### C. Selected final model and efficiency variants

```bash
python scripts/run_all.py final
python scripts/run_all.py widths
python scripts/run_all.py slim
```

These use the longer final schedule. They are not equal-budget additions to the
1,500-step ablation table. The default outputs include `checkpoints/final_s0/best.pt`
and `checkpoints/final_slim_w075_s0/best.pt`.

### D. QC loss comparison and calibration

```bash
python scripts/run_all.py qc
python -m src.qc_eval
```

Six runs compare weighted CE and focal loss across three training seeds. Validation
macro-F1 chooses the loss; its seed-0 model is deployed. The evaluator fits a
temperature and confidence threshold, writes `results/qc/calibration.json` and
`qc_results_val.json`, and generates reliability/confusion and QC Grad-CAM figures.

### E. Efficiency, uncertainty, robustness and dataset explanations

```bash
python scripts/efficiency.py
python -m src.uncertainty_eval --split vimeo_val
python -m src.robustness --split vimeo_val --n 300
python -m src.explain --split vimeo_val --n 300 --n_fail 8
```

- Efficiency measures model size, operations, GPU/CPU latency, throughput, memory,
  pruning effects and quality; it also performs two magnitude-pruning fine-tunes.
- Uncertainty evaluates predicted scale versus real error and selects VFI thresholds
  on validation. It requires all three `abl_loss_l1_s*` checkpoints for the configured
  ensemble. If changing the selected recipe, update that ensemble choice consistently.
- Robustness probes corruptions/ood inputs, comparing student, teacher and average.
- Dataset explanations export flow/mask/risk/error panels, moving/static shortcut
  comparisons and eight failure candidates. Write human-reviewed causes and proposed
  fixes for at least five meaningful, distinct cases.

Run uncertainty before robustness/explanation because they read its threshold file.
Keep calibration and the trained checkpoints together: do not use old thresholds as
if calibrated for a newly retrained model.

## 6. Run the new routing comparison on CPU

After training, use the newly generated deployment checkpoints and calibration in
that workspace, or transfer them together to the laptop at the same relative paths.
Also transfer the selected QC checkpoint named in `results/qc/calibration.json`.
The new router configuration is `configs/adaptive_cpu.json`.

```bash
python -m src.course_experiment \
  --seeds 0 1 2 --repeats 3 --warmup 2 --threads 4 \
  --width 192 --height 128 \
  --output results/course_cpu/new_synthetic_s012
```

This compares all 11 methods on 11 conditions × 3 content seeds = 33 cases, with
363 pair/method records and three timed repetitions of each. It saves:

- `per_pair.csv`: actual quality, route, decisions, risk and individual timing repeats.
- `per_seed.csv`, `summary.csv`, `by_condition.csv`: aggregated scores.
- `manifest.json`: code/checkpoint/config hashes, machine information and timer scope.
- `pareto.png`, `failures/`, `report.md`: initial figures and interpretation notes.

These are **content seeds with frozen models**, not new training runs. Predictions
rejected by the policy are scored as their actual duplicate fallback. The timer covers
decoded RGB to emitted midpoint, excluding loading, video I/O, QC, repair and metrics.

For the supplied cache, score the entire natural validation set:

```bash
python -m src.course_experiment --split vimeo_val --all --seeds 0 \
  --fast-quality --timing-n 100 --repeats 3 --warmup 2 --threads 4 --no-git \
  --output results/course_cpu/my_new_validation
```

`--all --seeds 0` evaluates every triplet once; the seed changes ordering only. It
does not pretend to create three independent trials by repeating the same complete
dataset. `--fast-quality` reuses each frozen model's prediction across routing
policies during quality scoring. Latency is measured separately, without that cache,
on a fixed random sample of 100 pairs, with three repeats per method/pair. Emitted
pixels must match the quality pass exactly. `timings.csv` records this subset;
untimed rows have blank latency fields in `per_pair.csv`.

For smaller exploratory runs, omit `--all` and use `--n 100 --seeds 0 1 2`.
Those samples can overlap. `--width/--height` control synthetic fixtures only;
natural validation uses native cached resolution. Keep synthetic, validation and
test runs separate in figures and tables. `--no-git` disables provenance Git commands;
file hashes still identify the code, checkpoints, configuration and dataset.

The adaptive policy remains experimental. Natural validation must assess local motion,
false cuts, source preservation and missed corrections before adopting its thresholds.

To freeze a **completed validation** comparison without evaluating any test data:

```bash
python -c "from src.course_experiment import freeze_validation_policy; freeze_validation_policy('results/course_cpu/my_new_validation', 'configs/my_frozen_policy.json')"
```

This retains the predeclared candidate if its mean PSNR is at most 0.2 dB below
`student_policy`; it does not search thresholds. It records measured call savings
and speedup even when they are zero or negative. Freezing identifies the candidate
for a final comparison; it is not certification of a speed benefit or QC/repair safety.
Existing frozen policies are never overwritten. Use the chosen frozen path in the
later test command; the current local candidate is `configs/adaptive_cpu_validated.json`.
`validation_decision.json` records that choice. `static_threshold_sensitivity.csv`
reconstructs alternative branch quality from saved predictions as an exploratory
diagnostic; it does not measure latency or silently select a different threshold.

## 7. Test repair and source-frame preservation

Generate a clean clip and score all four policies against its independent 2× reference:

```bash
mkdir -p videos
python scripts/generate_demo_video.py --output videos/new_clean.mp4 \
  --fps 12 --seconds 6 --width 640 --height 360 --seed 10
python -m src.repair_experiment \
  --input videos/new_clean.mp4 --reference videos/new_clean_reference_2x.mp4 \
  --manifest videos/new_clean.json --threads 4 --max_side 640 \
  --output results/course_cpu/new_clean_repairs
```

Then use three independent corruption fixtures with increasing motion:

```bash
for spec in "20 0.7" "21 1.1" "22 1.4"; do
  read -r seed speed <<< "$spec"
  python scripts/generate_demo_video.py \
    --output "videos/new_corrupt_s${seed}.mp4" \
    --seed "$seed" --speed "$speed" --defects mixed \
    --fps 6 --seconds 4 --width 320 --height 180
  python -m src.repair_experiment \
    --input "videos/new_corrupt_s${seed}.mp4" \
    --reference "videos/new_corrupt_s${seed}_reference_2x.mp4" \
    --manifest "videos/new_corrupt_s${seed}.json" \
    --threads 4 --max_side 320 \
    --output "results/course_cpu/new_corrupt_s${seed}"
done
```

The four policies are original, uncertainty-veto-only, both repair guards without
static/cut dispatch, and full adaptive. Each directory contains four output videos,
decision CSVs, per-input metric CSVs and `comparison.json`.

Score harmful edits on clean inputs, actual defect improvements, edit precision,
review rate, full-output MSE and processing time. A repair attempt is not necessarily
a successful correction. Recall is undefined on a clean-only fixture.
Reusing seeds 20/21/22 reproduces the earlier synthetic confirmation settings. For a
genuinely new confirmation, declare new content seeds before inspecting results and
freeze thresholds first. These are synthetic checks, not natural shifted testing.

## 8. Explain model behaviour and inspect a demo

```bash
python -m src.explain_pair --video videos/new_clean.mp4 --index 12 \
  --max_side 320 --threads 4 --occlusion-grid 4 \
  --output results/course_cpu/new_pair_explanation

python -m src.pipeline videos/new_clean.mp4 videos/new_clean_guarded.mp4 \
  --device cpu --threads 4 --max_side 640 \
  --policy configs/adaptive_cpu.json --csv videos/new_clean_guarded.csv
```

The pair export contains `explanation.png`, `midpoint.png`, `sensitivity.png` and
`explanation.json`: endpoint images, raw neural prediction, predicted risk, flow,
blend mask, QC Grad-CAM, deletion/random-control diagnostic, temporal-difference
channel ablation and VFI tile sensitivity. A 4×4 grid adds 16 neural passes.

QC CAM explains the second observed input's defect class; flow/mask/risk describe
interpolation. Keep unsuccessful/negative attribution checks in the report.
The pipeline emits `2*N-1` frames at twice input FPS, including duplicate fallbacks,
buffers the clip, and does not preserve audio. `python app.py` launches the interactive
demo; its default policy is the original one, not the opt-in guarded CLI policy.

## 9. Export detailed report visualizations

**New code:** `scripts/visualize_new_run.py`. This reads saved measurements only,
does not run inference/training, and does not invoke Git. It creates a new output
directory, exports every generated figure as **220-DPI PNG and vector PDF**, exports
the underlying CSV tables, and writes source SHA-256 hashes plus figure captions.
It refuses to overwrite an existing report directory.

CPU-only/new-extension report:

```bash
python scripts/visualize_new_run.py \
  --routing results/course_cpu/new_synthetic_s012 \
  --repairs results/course_cpu/new_corrupt_s20 \
            results/course_cpu/new_corrupt_s21 \
            results/course_cpu/new_corrupt_s22 \
  --output results/report_figures/new_extension
```

Complete report after the GPU stages, with all optional evidence explicitly selected:

```bash
python scripts/visualize_new_run.py \
  --routing results/course_cpu/new_natural_val_s012 \
  --repairs results/course_cpu/new_corrupt_s20 \
            results/course_cpu/new_corrupt_s21 \
            results/course_cpu/new_corrupt_s22 \
  --training-runs results/runs \
  --baseline-summary results/eval/summary.json --baseline-split vimeo_val \
  --qc results/qc/qc_results_val.json \
  --efficiency results/efficiency.json \
  --output results/report_figures/new_full_validation
```

Optional inputs are **not discovered automatically**, preventing an accidental mixture
of old GPU evidence and a new CPU run. If supplying historical records intentionally,
label them historical in the report. A manifest establishes file provenance, not that
training was rerun locally. Run the exporter separately for each routing dataset.

The natural-baseline plot defaults to the six main method tags. Use
`--baseline-methods` followed by explicit saved evaluator tags if you want a different
selection, rather than mixing every debug/ablation record into one crowded figure.

| Figure basename | What it shows |
|---|---|
| `routing_quality_latency` | Nonstatic/noncut PSNR, SSIM and latency; mean ± sample SD across content/sampling-seed means. |
| `routing_pareto` | Quality/cost points and nondominance, with an outside key that avoids overlapping method labels. |
| `condition_psnr`, `condition_latency`, `condition_neural_calls` | Annotated per-condition heatmaps and CSVs. |
| `condition_psnr_gain_over_existing_policy` | Paired per-condition gains/losses relative to the existing policy, excluding static/cut fixtures. |
| `routing_routes`, `routing_decisions` | Stacked observed route/insert/flag/reject distributions. |
| `repair_preservation_tradeoff` | Harmful clean-edit rate, actual defect improvement and known-defect edit precision, using pooled frame counts. |
| `repair_quality_review_runtime` | Whole-output MSE, input review fraction and processing time for each supplied fixture. |
| `training_ablations` | Individual training-seed dots and mean/sample SD for PSNR, SSIM and LPIPS; equal iteration budget checked. |
| `training_validation_progress` | Actual recorded fixed-subset checkpoint PSNR, individual seeds and mean trajectories. |
| `natural_baselines` | Duplicate, average, Farnebäck, teacher and final full/slim quality on one selected split; missing methods are listed in notes. |
| `qc_confusion` | Counts and row-normalized recall for each available validation/ID/shift confusion matrix. |
| `qc_shift_calibration` | Macro-F1, high-cost recall and ECE against stated targets for the available splits. |
| `model_efficiency` | Model size and GPU latency versus validation quality, with original GPU identity. |

Only figures whose sources were supplied are generated. `CAPTIONS.md` explains the
metric, denominator and interpretation of each export; `figure_manifest.json` records
the exact inputs. Repair timings and review rates remain available in
`repair_per_clip.csv`; do not interpret single-pass clip timing as repeated latency.
`repair_pooled_counts.csv` reports exact pooled numerators/denominators, not an average
of percentages from clips with different numbers of defects.

Existing detailed figures are still relevant and are generated by their original stages:

- `results/figures/qc_calibration.png`: genuine reliability points before/after
  temperature scaling, plus confusion. ECE alone cannot reconstruct a reliability curve.
- `results/figures/qc_gradcam.png`: example QC class attributions.
- `results/figures/uncertainty_*.png`: error/risk calibration, sparsification and coverage
  analysis from `src.uncertainty_eval`.
- `results/figures/robustness_*.png`: corruption/ood analysis from `src.robustness`.
- `results/explain/` and `results/failure_cases/`: visual panels with ground truth,
  predictions, errors, flow, mask and risk.
- `results/course_cpu/new_pair_explanation/`: explanation and input-sensitivity panels
  without requiring the natural datasets or RAFT.

Some existing figure files are PNG-only. The new exporter produces PNG/PDF pairs for
the figures in its table; it does not invent missing per-example calibration data or
an unrecorded training-loss curve. Validation-progress plots are not training loss.

Use PDF figures in LaTeX, for example:

```latex
\includegraphics[width=\linewidth]{results/report_figures/new_full_validation/training_ablations.pdf}
```

Run the aggregation checks before exporting:

```bash
python -m unittest discover -s tests
```

## 10. Frozen comparison and report figures on the test set

The historical `scripts/final_eval.py` refuses to run when
`results/final/DONE.json` exists. Preserve that marker. It is the original study's
orchestrator, not a new all-method extension evaluator: **it does not automatically
include Farnebäck, the adaptive routing variants or repair-preservation experiments**.
Do not claim it evaluates the new contribution end to end.

The new `src.course_experiment` supports an explicit `vimeo_test --final` mode.
It requires a frozen policy selected using `vimeo_val`, with matching checkpoint
and uncertainty-calibration hashes. It refuses test mode before opening the test
dataset when this gate fails. It does not reset or overwrite the original final study.

The following command was completed on CPU from the project root. It is retained
as the execution recipe; the output directory already exists. A deliberate future
reproduction needs a new output name and the same frozen artifacts:

```bash
python -m src.course_experiment --split vimeo_test --final --all --seeds 0 \
  --policy configs/adaptive_cpu_validated.json \
  --fast-quality --timing-n 100 --repeats 3 --warmup 2 --threads 4 --no-git \
  --output results/course_cpu/vimeo_test_frozen
```

Then generate the final comparison figures, without additional inference:

```bash
python scripts/visualize_new_run.py \
  --routing results/course_cpu/vimeo_test_frozen \
  --case-ids data/processed/vimeo_test/ids.json \
  --output results/report_figures/vimeo_test_frozen
```

This exports PNGs, vector PDFs, numeric tables and captions for the new comparison.
In addition to aggregate quality/latency and route plots, it includes per-example
distributions, paired method comparisons, predicted-scale versus observed-error
diagnostics, and the effect of the frozen rejection decisions. `--case-ids` adds
source-group score tables and 95% group-bootstrap intervals for paired PSNR gains.
Whole groups are resampled, keeping all their triplets; these are sampling intervals,
not independent training seeds. The ID file must match the evaluated cache hash.
At the measured laptop rate, a 3,782-triplet native-resolution test cache is estimated
at **25–35 minutes** for the comparison command above; the completed run took
27 minutes 56 seconds. Statistical figure export takes seconds.
Its captions distinguish full-set quality from the 100-pair uncached timing sample.
Do not change settings after inspecting test scores. Use a new output name if the
chosen directory already exists. Add the optional historical evidence arguments from
Section 9 only when you intend to include those separately identified training/QC
results; validation diagnostics are not final test figures.

For a complete figure pack that also includes the team's **previously saved**
training, QC, GPU efficiency and synthetic repair evidence, explicitly request them:

```bash
python scripts/visualize_new_run.py \
  --routing results/course_cpu/vimeo_test_frozen \
  --case-ids data/processed/vimeo_test/ids.json \
  --repairs results/course_cpu/heldout_corrupt_seed20 \
            results/course_cpu/heldout_corrupt_seed21 \
            results/course_cpu/heldout_corrupt_seed22 \
  --training-runs results/runs \
  --baseline-summary results/eval/summary.json --baseline-split vimeo_test \
  --baseline-methods duplicate average teacher student_final_s0 student_final_slim_w075_s0 \
  --qc results/qc/qc_results_final.json --efficiency results/efficiency.json \
  --output results/report_figures/vimeo_test_complete
```

This produces 21 PNG/PDF figure pairs: 13 from the fresh midpoint test records,
and eight from the explicitly supplied historical/context evidence. The teacher
comparison is archived; the current CPU runner does not load the teacher. The
synthetic repair scores and earlier QC evaluation remain separate from natural
midpoint reconstruction. No training, QC evaluation or repair inference is rerun
by this exporter. Dense scatter points are rasterized inside PDF figures while
labels, axes and most plot elements remain vector graphics.

The completed local pack additionally includes five `qualitative_test_idx*.pdf/png`
panels for fixed test indices 0/945/1890/2835/3781, totaling 26 pairs. Each panel shows
inputs, true middle, five method outputs and errors on a shared display scale. They
were selected independently of scores, then rendered with brief extra forward passes
after timing finished. `qualitative_source.py` preserves the rendering code and
`qualitative_checks.json` records byte hashes and metric agreement. Recreated outputs
can differ slightly across CPU processes: the largest observed PSNR difference was
0.000027 dB, SSIM 3.0e-7 and MAE 3.5e-8. The reported test scores remain the original
evaluation scores. All 1,100 outputs checked within the quality/timing process matched
exactly. The earlier five worst-output panels remain separate in the run's `failures/`.

Interpret `routing_frozen_rejection_impact.pdf` carefully: predicted uncertainty has
strong association with raw error (Pearson 0.904, rank correlation 0.918), but this
does not make duplication a better reconstruction. Rejection lowered mean PSNR by
0.2128 dB overall. Do not tune new thresholds or a different fallback using these test
scores; any further development belongs on validation followed by a new protocol.

The general `src.evaluate` supports raw student/teacher comparisons. The CPU runner's
11 methods do not require the teacher checkpoint. The repair runner requires a
synthetic generator manifest and clean reference. Natural held-out repair evaluation
needs annotated video and an explicitly defined protocol; triplet quality does not
establish source-frame preservation, defect repair or QC calibration.

The original test results are already known for the original trained study. Describe
this as a frozen-policy follow-up comparison, not a newly blind test of the whole
project. Keep repair-preservation claims within their separately evaluated scope.

## 11. Code/config commit checklist for these additions

This is a list of implementation files, **not a claim about current staging status**.
No Git commands were run to prepare it. Include these changes where not already committed:

```text
app.py
src/adaptive.py
src/analysis_common.py
src/attribution.py
src/baselines.py
src/course_experiment.py
src/evaluate.py
src/explain.py
src/explain_pair.py
src/pipeline.py
src/qc_eval.py
src/repair_experiment.py
configs/adaptive_cpu.json
configs/adaptive_cpu_validated.json
scripts/audit_course_project.py
scripts/visualize_new_run.py
tests/test_adaptive.py
tests/test_baselines.py
tests/test_report_visualizations.py
```

Earlier generator/runtime-install work, if not already committed:

```text
scripts/generate_demo_video.py
requirements-app.txt
```

Existing training code/configs and `requirements.txt` must be present on the GPU
machine. The optional notebook wrappers were removed during cleanup; the audit,
CLI experiments and figure exporter provide the active analysis workflow.

For the requested code-only commit, exclude `README.md`, `docs/COURSE_PROJECT.md`,
`docs/MODEL_CARD.md`, `docs/`, PDFs, `scripts/build_pipeline_guide.sh` (PDF-document helper),
generated `results/`, videos, environments and raw/processed data. `NEW_RUN.md` is the
one new information document requested here; include it separately only if you want
the run instructions in that commit. Keep trained/calibration artifacts as a matched
reproducibility bundle when moving between machines, even if they are excluded from
the source-code commit.
