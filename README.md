# Trustworthy Video Frame Generation & Bad-Frame Repair (AI341, GIKI, Fall 2026)

The system does three things:
1. It generates intermediate frames (2× frame rate). This is video frame interpolation (VFI).
2. It detects bad frames (frozen, blurred, compressed, glitched) and repairs them from their neighbours.
3. It reports how unsure it is. For each frame it decides **keep / auto-repair / flag for human review**.

## For collaborators: run the web app (no GPU needed)
The trained model files (31 MB) are included in this repository, so you only need Python and the packages.
```powershell
git clone https://github.com/Abdul-Rafay-246/DNN-proj.git
cd DNN-proj
py -3.11 -m venv .venv                                   # Python 3.11 (3.10–3.12 should also work)
.venv\Scripts\python.exe -m pip install -r requirements-app.txt   # ~250 MB CPU-only PyTorch + Gradio
.venv\Scripts\python.exe app.py                          # then open http://127.0.0.1:7860
```
On Linux (Python 3.10–3.12):
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-app.txt
python -m src.pipeline "videos/my_video.mp4" "videos/my_video_improved.mp4" --csv "videos/my_video_decisions.csv"
# Or launch the web app:
python app.py
```
Replace `my_video.mp4` with your video's filename. The app requirements select compatible
NumPy, Pillow, pandas and Matplotlib versions on Python 3.10; the full training requirements need Python 3.11+.

- **Frame tab:** upload two consecutive frames → generated middle frame, uncertainty heatmap, decision.
- **Video tab:** upload a short clip (first 10 s, ≤ 720p) → 2× frame-rate video and a per-frame decision log.
- **Speed:** on a CPU about 0.5–1 s per 720p frame, so the 10 s video tab takes a few minutes. On an NVIDIA GPU, install
  `requirements.txt` instead (CUDA build, ~3 GB) for ~15 ms per frame.
- **Faster model:** `$env:VFI_CKPT = "checkpoints/final_slim_w075_s0/best.pt"` before `python app.py` (−0.6 dB, ~1.3× faster).
- **Any longer video, from the command line:** `.venv\Scripts\python.exe -m src.pipeline in.mp4 out_2x.mp4 --csv log.csv`
- **Included weights:** `checkpoints/final_s0/best.pt` (final student), `checkpoints/final_slim_w075_s0/best.pt` (slim),
  `checkpoints/qc_ce_s0/best.pt` (bad-frame classifier). Everything else (datasets, the RIFE teacher, training checkpoints)
  is only needed to retrain; see "Reproduce everything" below.

## Quick start (full development setup, NVIDIA GPU)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe scripts\check_env.py        # writes env_report.md
```
**Results and verdict: see `RESULTS.md`.** Design decisions in plain language: `NOTES_FOR_VIVA.md`.

### Use the trained system
```powershell
.venv\Scripts\python.exe app.py                                              # Gradio demo (frame tab + video tab)
.venv\Scripts\python.exe -m src.pipeline in.mp4 out_2x.mp4 --csv log.csv       # any video: QC + repair + 2x FPS + decision log
```

### Reproduce everything (order matters; each step writes its results files)
| Step | Command | Output |
|---|---|---|
| Data | `scripts/check_vimeo.py data/raw/vimeo/archive.zip`, `scripts/prepare_vimeo.py data/raw/vimeo/archive.zip`, `scripts/download_data.py`, `scripts/fetch_snufilm_ranges.py`, `scripts/prepare_davis.py`, `scripts/build_skip_set.py`, `scripts/lock_shift.py` | `data/processed/`, `data/LOCKED_SHIFT.txt` |
| Data analysis | `scripts/analyze_data.py` | `results/motion_table.md`, `results/figures/motion_hist.png` |
| Baselines + teacher (val) | `python -m src.evaluate --splits vimeo_val vimeo_test` | `results/eval/` |
| Schedule check | `scripts/check_short_schedule.py` | `results/schedule_check.md` |
| Ablations (5 configs × 3 seeds) | `scripts/run_all.py ablations`, then `scripts/summarize_ablations.py 1500` | `results/ablations.md` |
| Final student, widths, slim head | `scripts/run_all.py final`, `... widths`, `... slim` | `checkpoints/final*`, `results/runs/` |
| Efficiency (incl. magnitude pruning) | `scripts/efficiency.py` (calls `prune_finetune.py` and `plot_pareto.py`) | `results/efficiency.md`, `results/figures/pareto.png` |
| Uncertainty + decision thresholds (val) | `python -m src.uncertainty_eval` | `results/uncertainty/`, `results/uncertainty_tau.json` |
| Robustness / OOD (val) | `python -m src.robustness` | `results/robustness_vimeo_val.json` |
| Explainability + failure cases (val) | `python -m src.explain` | `results/explain/`, `results/failure_cases/` |
| QC classifier | `scripts/run_all.py qc`, then `python -m src.qc_eval` | `results/qc/` |
| **Final evaluation (ONCE)** | `scripts/final_eval.py` | everything above on test_id + locked sets, `results/final/DONE.json` |

## Layout
See the project plan. `configs/` holds the configs (one YAML per experiment). `src/` holds the code.
Each run writes to `results/runs/<name>/`, which holds `config.yaml`, `run_info.json` (git hash and versions)
and `metrics.json`. Figures go in `results/figures/`, and every figure is regenerated by a script.

## Sources, citations and licences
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

An AI coding assistant was used. See `AI_DISCLOSURE.md`.
