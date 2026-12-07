# 10. Setup, files, commands, and reproduction

[Reading index](README.md) · Previous: [Explainability](09_explainability_and_failure_analysis.md) · Next: [Glossary and evidence](11_glossary_and_evidence_index.md)

## 10.1 Choose the level of reproduction

| Goal | Need a GPU? | Need data? | Need trained weights? |
|---|---|---|---|
| Read the guides/reports and existing figures | No | No | No |
| Re-export statistical figures from saved results | No | Identity JSON for optional group analysis; no image arrays | No |
| Process a short video or explain a pair | No, CPU supported | Your video/images | Full VFI and QC/calibration bundle |
| Repeat the 11-method natural comparison | No | Validation/test cache | Full and slim VFI weights; system also loads QC if calibration is present |
| Repeat synthetic repair confirmation | No | Generator output and aligned reference | Full VFI and QC/calibration bundle |
| Retrain formal ablations, final family, QC | Yes for the current entry points | Training and validation data | Teacher weights; pretrained QC initialization |
| Repeat archived uncertainty/robustness/GPU profiling | Yes for the current entry points | Corresponding datasets and locks | All required archived checkpoints, some absent locally |

Inference does not update weights. Repeating data seeds or adding a classical baseline does not require retraining.

## 10.2 Repository layout

```text
src/models/              teacher, student, QC, backward warp
src/                     datasets, losses, training, evaluation, policies
configs/                 inherited training recipes and routing JSON
scripts/                 preparation, experiment orchestration, figure/report tools
checkpoints/             saved model states
data/raw/                original downloads and external teacher weights
data/processed/          prepared NumPy caches
results/runs/            resolved settings, metrics, logs for training runs
results/course_cpu/      frozen CPU experiments, repair tests, explanations
results/report_figures/  report PNG/PDF figures, CSVs, captions, manifests
docs/                    reports, course brief, report assets
Reading/                 this explanatory reading set
videos/                  personal input/output videos, currently ignored
```

Datasets, virtual environments, and most checkpoints are excluded by `.gitignore`. Three deployment `best.pt` paths are exceptions. A clone can contain the code and recorded evidence while still missing the data or archived training weights needed for full re-evaluation.

## 10.3 CPU environment

Run commands from the repository root. If `venv/` already exists, activate it:

```bash
source venv/bin/activate
python --version
python -m pip install -r requirements-app.txt
```

For a new environment instead:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements-app.txt
```

Use `python -m pip` so installation targets the interpreter being used. The runtime requirements include CPU torch 2.11.0 and torchvision 0.26.0, plus video/plotting dependencies. They use Python-version markers: on Python 3.10, for example, NumPy is **2.2.6**, rather than the **2.4.6** training-environment pin. Do not install the CUDA training requirements into the CPU environment just to run the new comparison.

These are repository-pinned environments, not a promise that any future interpreter/platform combination resolves identically. The recorded run manifest contains the installed versions actually used. Basic import inspection:

```bash
python -c "import torch, numpy, cv2; print(torch.__version__, numpy.__version__, cv2.__version__); print('CUDA available:', torch.cuda.is_available())"
```

No GPU is necessary for the CPU commands below. The reports can also be read without installing Python.

## 10.4 The matched deployment bundle

Preserve these together:

```text
checkpoints/final_s0/best.pt
checkpoints/final_slim_w075_s0/best.pt
checkpoints/qc_ce_s0/best.pt
results/uncertainty_tau.json
results/qc/calibration.json
configs/adaptive_cpu_validated.json
```

Full VFI is needed for the main system, slim for its comparison, and QC for source inspection/repair. The QC JSON names its matching checkpoint. VFI thresholds belong to the calibrated full model; choosing `--vfi` with another checkpoint does not automatically calibrate it. For that reason, the CPU benchmark scores slim as raw RGB.

The frozen JSON also fingerprints relevant implementation files. If those files or weights change, the protected final comparison should refuse to run under the old freeze. Create a new validation protocol for a modified system rather than overwriting hashes to bypass the check.

## 10.5 Generate a meaningful short demo

The generator makes textured motion, shapes, and occlusion rather than only a counter. It can also plant defects and independently render a clean twice-FPS reference.

```bash
mkdir -p videos
python scripts/generate_demo_video.py \
  --output videos/reading_demo.mp4 \
  --fps 6 --seconds 4 --width 320 --height 180 \
  --speed 0.7 --seed 20 --defects mixed
```

This creates `videos/reading_demo.mp4`, `videos/reading_demo_reference_2x.mp4`, and `videos/reading_demo.json`. The manifest gives exact zero-based defect positions. Output paths are relative to the current working directory. The generator prints the paths; it refuses overwriting unless explicitly given `--force`.

## 10.6 Process a video

```bash
python -m src.pipeline \
  videos/reading_demo.mp4 videos/reading_demo_improved.mp4 \
  --device cpu --threads 4 --max_side 640 \
  --policy configs/adaptive_cpu_validated.json \
  --csv videos/reading_demo_decisions.csv
```

This performs QC, enabled source guards, midpoint routing, video writing, and CSV output. It prints absolute output paths. The policy is experimentally conservative; its name does not certify source-repair safety. Omit `--policy` to use original source-repair behavior and the existing midpoint risk policy.

The default model is full VFI. Do not equate a larger output FPS with that many unique high-quality generated images: rejection duplicates an endpoint, and the current policy has the measured fallback limitation described in [Guide 8](08_metrics_evaluation_and_findings.md).

## 10.7 Repeat frozen natural validation/test inference

Use **new output names**; the runner refuses to overwrite existing experiments. These commands repeat evaluation of the existing system, not training or tuning. CPU validation needs `data/processed/vimeo_val/`; test needs `vimeo_test/`.

```bash
python -m src.course_experiment \
  --split vimeo_val --all --seeds 0 --fast-quality \
  --timing-n 100 --repeats 3 --warmup 2 --threads 4 --no-git \
  --policy configs/adaptive_cpu_validated.json \
  --output results/course_cpu/reading_validation_repeat
```

```bash
python -m src.course_experiment \
  --split vimeo_test --final --all --seeds 0 --fast-quality \
  --timing-n 100 --repeats 3 --warmup 2 --threads 4 --no-git \
  --policy configs/adaptive_cpu_validated.json \
  --output results/course_cpu/reading_test_repeat
```

The measured previous runs took **8.25 minutes validation** and **27.93 minutes test** on the i3-1315U. They are observations for those cache sizes, settings, and machine conditions, not fixed deadlines.

Each run produces `manifest.json`, `per_pair.csv`, `per_seed.csv`, `summary.csv`, `by_condition.csv`, `timings.csv` in fast-quality mode, `report.md`, `pareto.png`, and failure panels. The completed original run additionally contains saved audit/analysis companions. The runner snapshots the experiment implementation and uncertainty thresholds; the manifest records hardware/software/configuration identities.

`--all` requires exactly one ordering seed. It evaluates every case once, so adding seeds 1 and 2 would not produce three newly trained models. `--no-git` suppresses the harness's Git provenance query; most older training/repair/explanation entry points do query Git for metadata.

For a **new policy**, first develop and compare it using validation, then freeze the completed validation candidate to a new path:

```bash
python -c "from src.course_experiment import freeze_validation_policy; freeze_validation_policy('results/course_cpu/my_new_validation', 'configs/my_new_frozen_policy.json')"
```

This retains a candidate meeting the declared quality budget; it does not optimize thresholds or establish a speed benefit. The existing test results remain the results of the original frozen candidate. Do not treat repeated test inspection as fresh blind selection evidence.

## 10.8 Recreate figures without model inference

The existing complete 26-panel pack is already available. To create a new statistical pack from saved measurements:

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
  --qc results/qc/qc_results_final.json \
  --efficiency results/efficiency.json \
  --output results/report_figures/reading_statistical_repeat
```

This reads records, exports **21 PNG/PDF pairs** with CSVs/captions/checksums, and runs no models or Git commands. The full original pack has five **additional** qualitative panels rendered by its saved `qualitative_source.py`, making 26 total. That separate renderer is tied to original paths, loads models/data, and performs extra display inferences; it is not included in the general statistical exporter.

Omit optional historical inputs if you want only the fresh test analyses. Omit `--case-ids` if the identity file is unavailable, accepting that source-group bootstrap figures will then be omitted. The exporter checks supplied IDs against the experiment metadata.

## 10.9 Inspect a pair and compare repair policies

For QC CAM, flow/mask/scale views, and 16 tile interventions:

```bash
python -m src.explain_pair \
  --video videos/reading_demo.mp4 --index 12 \
  --max_side 640 --threads 4 --occlusion-grid 4 \
  --policy configs/adaptive_cpu_validated.json \
  --output results/course_cpu/reading_pair_explanation
```

`--index 12` selects decoded frames 12 and 13; QC explains the second. This command writes `explanation.png`, `midpoint.png`, `sensitivity.png`, and `explanation.json`. Use `--occlusion-grid 0` to skip repeated sensitivity inference. It records a Git hash through the existing helper.

For the four source-repair policies on the generated clip:

```bash
python -m src.repair_experiment \
  --input videos/reading_demo.mp4 \
  --reference videos/reading_demo_reference_2x.mp4 \
  --manifest videos/reading_demo.json \
  --policy configs/adaptive_cpu_validated.json \
  --max_side 640 --max_seconds 4 --threads 4 \
  --output results/course_cpu/reading_repair_repeat
```

This runs actual QC/repair/insertion inference for each policy and saves videos, decision logs, input-slot metrics, and `comparison.json`. It is not merely figure generation. It needs an aligned clean reference at twice input FPS and records Git provenance. Do not run it on a random video with an unrelated reference.

## 10.10 Full training reproduction is a separate workflow

Use the CUDA environment specified by [requirements.txt](../requirements.txt), matching hardware/software compatibility, rather than replacing the CPU environment. Provide the integrity-checked Vimeo source, prepared train/validation caches, external RIFE teacher at its configured raw-data path, and pretrained QC weights/download access.

The stage commands are:

```bash
python scripts/run_all.py ablations
python scripts/run_all.py final
python scripts/run_all.py widths
python scripts/run_all.py slim
python scripts/run_all.py qc
```

They represent the 27 core runs, not masked-pruning fine-tunes or every archived evaluation. The orchestrator skips run names whose metrics say `finished=true`, and VFI can resume from `last.pt`. To carry out genuinely new training repetitions, plan distinct run names/outputs and preserve existing records. The old final-evaluation workflow has its own completed marker and dataset locks; do not erase them as a shortcut to reproducing the CPU follow-up.

Many archived checkpoints are deliberately not in the lightweight deployment checkout. Obtain them or retrain their runs before promising to rerun an ensemble or all width/ablation evaluations. Their saved metrics remain readable even when those checkpoint files are absent.

## 10.11 Common issues

| Symptom | Check |
|---|---|
| `ModuleNotFoundError` for NumPy/torch | Activate the intended environment and install via that interpreter's `python -m pip`. |
| NumPy training pin fails on Python 3.10 | Use the runtime requirements with version markers for CPU work. |
| Video output seems missing | Read the printed absolute path; confirm the command's working directory and successful exit. |
| Output directory already exists | Choose a new experiment name rather than overwriting evidence. |
| Frozen-policy identity error | Check matching weights/config/code; validate a genuinely new system instead of altering saved hashes. |
| QC checkpoint missing | Supply the checkpoint named by calibration; VFI-only behavior does not reproduce QC/repair results. |
| RAM grows with clip length | Application buffers the full clip; reduce duration/resolution or implement streaming in a separate change. |
| “11 methods” but only two neural checkpoints loaded | Expected: seven method rows reuse full-model weights, plus slim and three nonlearned references. |
| Statistical export gives 21 rather than 26 figure pairs | The five fixed-index qualitative panels use the separate saved renderer. |

No training, evaluation, installation, or Git operation is needed merely to read this set. Commands above describe explicitly chosen reproduction work; they were not executed to create these guides.

## 10.12 The optional browser demo

```bash
python app.py
```

Open the printed local Gradio URL. The frame tab accepts two equally sized images and returns raw midpoint RGB, a scale heatmap, and the risk decision; its explanation control adds flow, blend mask, and QC CAM/control results. The video tab processes at most the first **10 seconds**, with longest side **1280**, and displays the decision table.

The browser app currently builds `System` **without an adaptive policy**, so it uses the original source-repair and midpoint-risk behavior. Use the CLI with `--policy` for the guarded/adaptive comparisons. Its resolution label says “720p,” but actual resizing is by longest side and does not enforce a 720-pixel height for every aspect ratio.

The UI also needs `results/uncertainty/vimeo_val_per_frame.npz`. Its displayed interpolation “confidence score” is **one minus the validation empirical risk percentile**, not a calibrated probability of correctness. This is a third quantity distinct from QC softmax confidence and the absolute scale u. The heatmap is divided by its own 99th-percentile b for display, so brightness across different pairs is not an absolute shared risk scale.

`VFI_CKPT` can select another student, but this changes neither the saved full-model thresholds nor the validation-percentile reference automatically. On a CPU the system uses FP32 even though the app's introductory text describes FP16. Implementation and saved manifests determine precision; UI wording is not a measurement. The pair tab displays raw RGB even when its text says the frame was not inserted, while whole-video rejection actually emits a duplicate.
