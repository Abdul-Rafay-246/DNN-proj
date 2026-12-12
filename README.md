# Video Frame Improvement — AI341

Generate intermediate video frames, detect frozen/glitched inputs, and record repair
and review decisions. The included full/slim VFI and QC weights run on CPU.

**Start with [NEW_RUN.md](NEW_RUN.md)** for the recommended fast path: reuse the existing
three-seed training results, run the new frozen-model comparisons, and export report figures.
No GPU retraining is needed for that path.

## Run a video

From the repository root on Linux:

```bash
source venv/bin/activate
python -m pip install -r requirements-app.txt
python -m src.pipeline videos/test.mp4 videos/test_improved.mp4 \
  --device cpu --threads 4 --max_side 640 --csv videos/test_decisions.csv
```

For a new environment, first run `python3 -m venv venv`. Replace `videos/test.mp4`
with your input. The CLI prints the absolute output location. It emits `2*N-1` frames
at twice the input FPS, buffers the full clip, and does not preserve audio.

Launch the interactive frame/video demo with `python app.py`.

## Web dashboard

```bash
python dashboard/server.py        # then open http://127.0.0.1:8000
```

Upload a clip in the browser and get the 2×-FPS video back, shown side by side with the
input on a synced loop, with the per-frame decision log and the training/testing data stats.
No Node.js is needed to run it; see [dashboard/README.md](dashboard/README.md) to edit and rebuild the frontend.

## Generate a controlled demo

```bash
python scripts/generate_demo_video.py --output videos/demo.mp4 \
  --fps 12 --seconds 6 --width 640 --height 360
```

This also writes a clean `videos/demo_reference_2x.mp4` and settings/defect manifest
`videos/demo.json`. Add `--defects mixed` with a new output name to test repair.

## Compare and explain

```bash
# Experimental guards are opt-in.
python -m src.pipeline videos/demo.mp4 videos/demo_guarded.mp4 \
  --device cpu --threads 4 --max_side 640 \
  --policy configs/adaptive_cpu.json --csv videos/demo_guarded.csv

# Frozen-model synthetic comparison; choose a new output directory.
python -m src.course_experiment --threads 4 \
  --output results/course_cpu/my_comparison

# Explain a pair without natural datasets or a GPU.
python -m src.explain_pair --video videos/demo.mp4 --index 12 \
  --max_side 320 --output results/my_explanation

# Export PNG/PDF report figures and CSV source tables.
python scripts/visualize_new_run.py \
  --routing results/course_cpu/my_comparison \
  --output results/report_figures/my_comparison

# Verify saved evidence and implementation behavior.
python scripts/audit_course_project.py
python -m unittest discover -s tests
```

The added classical reference is Farnebäck optical flow. The adaptive policy and its
four ablations use frozen neural weights. Its guards trade source preservation for
missed repairs; natural-video validation remains necessary before claiming generalization.
See [measured findings](results/course_cpu/CONCLUSIONS.md).

## Repository layout

| Location | Purpose |
|---|---|
| `app.py` | Gradio demo. |
| `dashboard/` | Web dashboard: FastAPI server plus the React frontend (built copy in `web/dist`). |
| `src/` | Models, training, evaluation, video processing and explanations. |
| `configs/` | Training recipes and adaptive-policy settings. |
| `scripts/` | Data preparation, experiment orchestration, audit and figure export. |
| `tests/` | Routing, classical-baseline and report-aggregation checks. |
| `checkpoints/` | Three deployment checkpoints. |
| `data/` | Dataset lock; place prepared validation/training caches here. |
| `results/` | Saved experiments, calibration, final evaluation and report figures. |
| `docs/` | Pipeline guide, course specification, results narrative and model card. |
| `videos/` | Local inputs/outputs; excluded from version control. |

Optional notebooks, retired helpers, earlier development runs and chronological notes
are preserved in one [development archive](results/archive/development_history.zip).
They are not needed by the active workflow. The 27 core training records, final
metrics, deployed weights and calibration remain at their original paths.

## Reference documents

- [Complete pipeline guide (PDF)](docs/pipeline_guide.pdf) and [LaTeX source](docs/pipeline_guide.tex).
- [Course protocol and requirements](docs/COURSE_PROJECT.md).
- [Original results and limitations](docs/RESULTS.md).
- [Model card, data provenance and software sources](docs/MODEL_CARD.md).
- [Original course brief](<docs/AI341_DNN_Project F26.pdf>).

Rebuild the guide with `bash scripts/build_pipeline_guide.sh`.

For independent GPU training reproduction, use Python 3.11+, the CUDA dependencies in
`requirements.txt`, prepared data and teacher weights. The full commands and the
fresh-run/archived-run distinction are in [NEW_RUN.md](NEW_RUN.md). Preserve the
existing final-evaluation marker and dataset locks.

The VFI student derives from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
and is fine-tuned with pruning/distillation. See the model card for citations and terms.
