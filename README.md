# Trustworthy Video Frame Interpolation & Bad-Frame Repair

A lightweight CPU-ready video processing pipeline that:
1. **Interpolates intermediate frames (2× FPS)** using a compact student network.
2. **Detects and repairs bad frames** (frozen or glitched) from neighbouring frames via a temporal quality classifier (MobileNetV3-Small).
3. **Quantifies uncertainty** per pixel (Laplace error scale) to **keep**, **flag for human review**, or **fall back** on uncertain frames.

![Qualitative interpolation, flow, blend mask, and uncertainty map](report/figures/qualitative.png)

## Built on RIFE

This project adapts **RIFE** (*Real-Time Intermediate Flow Estimation*):
> Zhewei Huang, Tianyuan Zhang, Wen Heng, Boxin Shi, and Shuchang Zhou. **"Real-Time Intermediate Flow Estimation for Video Frame Interpolation."** *ECCV 2022*. ([Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136740608.pdf) · [Practical-RIFE](https://github.com/hzwer/Practical-RIFE))

Our VFI student (`~3.95M` params; `~2.27M` slim) keeps three flow blocks from **Practical-RIFE v4.26**, fine-tuned with teacher distillation and equipped with a refinement and uncertainty head.

![Student vs. RIFE teacher and baselines across evaluation splits](report/figures/main_results.png)

## Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
python -m pip install -r requirements-app.txt

# Process a video (2x FPS + per-frame CSV decision log)
python -m src.pipeline input.mp4 output_2x.mp4 --device cpu --csv decisions.csv

# Or launch a UI
python app.py                 # Gradio frame/video demo
python dashboard/server.py    # FastAPI + React dashboard (http://127.0.0.1:8000)
```

Pretrained student and QC weights are included in `checkpoints/`. For full reproduction, results, and limitations, see [NEW_RUN.md](NEW_RUN.md), [docs/RESULTS.md](docs/RESULTS.md), and [docs/MODEL_CARD.md](docs/MODEL_CARD.md).
