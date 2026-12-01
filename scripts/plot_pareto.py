"""Draw the Pareto plots from results/efficiency.json (no GPU needed).   python scripts/plot_pareto.py

Three panels: val PSNR vs (a) 720p FP16 latency at batch 1, (b) 720p FP16 throughput at batch 8, (c) parameters.
Axes are zoomed to the data. Every model meets the course targets (<= 100 ms/frame, <= 25M params) by a wide
margin, so the targets are stated in the panel text rather than drawn far off to the right.
Grey = dominated: another model is at least as cheap AND at least as accurate.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SHORT = {"RIFE teacher": "T", "student w1.0": "F1.0", "student w0.75": "F0.75", "student w0.5": "F0.5",
         "w1.0 + 30% magnitude pruning": "P30", "w1.0 + 50% magnitude pruning": "P50",
         "slim w1.0": "S1.0", "slim w0.75": "S0.75", "slim w0.5": "S0.5"}
LEGEND = ("T = RIFE teacher;  F = full-head student (width);  S = slim-head student (width);\n"
          "P30 / P50 = F1.0 with 30% / 50% magnitude pruning + 3-min fine-tune")


def dominated(points, lower_is_better=True):
    out = set()
    for c, p, n in points:
        for c2, p2, n2 in points:
            cheaper = c2 <= c if lower_is_better else c2 >= c
            if n2 != n and cheaper and p2 >= p and (c2, p2) != (c, p):
                out.add(n)
    return out


def main():
    eff = json.loads((RES / "efficiency.json").read_text())
    M = eff["models"]
    panels = [("latency per frame, 720p FP16, batch 1 (ms) — lower is better",
               lambda r: r["latency"]["1280x720_fp16"]["median_ms"], True, "all ≤ 17 ms: course target ≤ 100 ms met"),
              ("throughput, 720p FP16, batch 8 (frames/s) — higher is better",
               lambda r: r["throughput_fps"]["1280x720_b8"], False, "offline processing (frames batched)"),
              ("parameters (M) — lower is better", lambda r: r["params_M"], True, "all ≤ 5.7M: course target ≤ 25M met")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    for ax, (lab, f, low, note) in zip(axes, panels):
        pts = [(f(r), r["val_fp16"]["psnr"], n) for n, r in M.items()]
        dom = dominated(pts, low)
        for c, p, n in pts:
            col = "#C44E52" if n == "RIFE teacher" else ("#AAAAAA" if n in dom else
                                                        ("#55A868" if n.startswith("slim") else "#4C72B0"))
            ax.scatter(c, p, s=80, color=col, edgecolor="k", zorder=3)
            ax.annotate(SHORT[n], (c, p), textcoords="offset points", xytext=(6, 4), fontsize=9)
        front = sorted((c, p) for c, p, n in pts if n not in dom)
        ax.plot(*zip(*front), "--", color="gray", lw=1)
        ax.set_xlabel(lab); ax.set_ylabel("Vimeo val PSNR (dB)")
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=9, color="green")
        ax.grid(alpha=0.3)
    fig.suptitle("Accuracy vs cost on " + eff["gpu"] + ".  Blue = full head, green = slim head, red = teacher, "
                 "grey = dominated.  (Frame averaging: " + f"{eff['baseline_average_val_psnr']:.2f} dB, off the bottom.)")
    fig.text(0.5, 0.005, LEGEND, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(RES / "figures" / "pareto.png", dpi=130)
    print("dominated (latency):", dominated([(M[n]["latency"]["1280x720_fp16"]["median_ms"], M[n]["val_fp16"]["psnr"], n) for n in M]))


if __name__ == "__main__":
    main()
