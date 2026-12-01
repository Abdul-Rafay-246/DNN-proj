"""Aggregate ablation runs: mean ± std over seeds 0/1/2 on VAL only, a bar chart, and a noise check.

Reads results/runs/<abl>_s<seed>/metrics.json. Writes results/ablations.csv, results/ablations.md and
results/figures/ablations_psnr.png.

"Larger than seed noise": the difference between an ablation and base counts as real only if
|mean_abl - mean_base| > 2 * sqrt(std_abl^2 + std_base^2) / sqrt(n), roughly a 95% interval of the
difference of two means. With n = 3 seeds this is a coarse test, which the report states.
The best config is chosen on VAL only. test_id is not evaluated for ablations (development rule:
only val during development; test_id is evaluated once, for the chosen models).
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS, RES = ROOT / "results" / "runs", ROOT / "results"
ITERS = sys.argv[1] if len(sys.argv) > 1 else "see config"
NAMES = {"base": "base (Charb+census, distill, 256², full aug)", "abl_loss_l1": "L1 only",
         "abl_no_distill": "no distillation", "abl_crop128": "128² crops", "abl_no_aug": "no augmentation"}
METRICS = ["val_psnr", "val_ssim", "val_lpips", "train_minutes"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for cfg in NAMES:
        for s in (0, 1, 2):
            p = RUNS / f"{cfg}_s{s}" / "metrics.json"
            if p.exists():
                m = json.loads(p.read_text())
                if m.get("finished"):
                    rows.append({"config": cfg, "seed": s, **{k: m[k] for k in METRICS}})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "ablations_runs.csv", index=False)
    g = df.groupby("config")[METRICS].agg(["mean", "std", "count"])
    g.to_csv(RES / "ablations.csv")

    base = g.loc["base"]
    lines = ["| Config | n | val PSNR | val SSIM | val LPIPS | train min | Δ val PSNR vs base | beyond seed noise? |",
             "|---|---|---|---|---|---|---|---|"]
    for cfg in NAMES:
        if cfg not in g.index:
            continue
        r = g.loc[cfg]
        n = int(r[("val_psnr", "count")])
        pm = lambda k, d=2: f"{r[(k, 'mean')]:.{d}f} ± {np.nan_to_num(r[(k, 'std')]):.{d}f}"
        if cfg == "base":
            delta, sig = "–", "–"
        else:
            d = r[("val_psnr", "mean")] - base[("val_psnr", "mean")]
            se = np.sqrt(np.nan_to_num(r[("val_psnr", "std")]) ** 2 + np.nan_to_num(base[("val_psnr", "std")]) ** 2) / np.sqrt(n)
            delta, sig = f"{d:+.2f}", ("yes" if abs(d) > 2 * se else "no")
        lines.append(f"| {NAMES[cfg]} | {n} | {pm('val_psnr')} | {pm('val_ssim', 4)} | {pm('val_lpips', 4)} | "
                     f"{pm('train_minutes', 1)} | {delta} | {sig} |")
    best = g[("val_psnr", "mean")].idxmax()
    lines += ["", f"Best config on **val** PSNR: `{best}`. Chosen on val only."]
    (RES / "ablations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    cfgs = [c for c in NAMES if c in g.index]
    x = np.arange(len(cfgs))
    for off, split, col in [(0.0, "val", "#4C72B0")]:
        ax.bar(x + off, g.loc[cfgs, (f"{split}_psnr", "mean")], 0.6,
               yerr=np.nan_to_num(g.loc[cfgs, (f"{split}_psnr", "std")]), capsize=4, label=split, color=col)
        for i, c in enumerate(cfgs):                       # individual seeds as dots
            ys = df[df.config == c][f"{split}_psnr"]
            ax.scatter(np.full(len(ys), x[i] + off), ys, color="k", s=10, zorder=3)
    ax.set_xticks(x, [NAMES[c].split(" (")[0] for c in cfgs], rotation=15)
    lo = df["val_psnr"].min()
    ax.set_ylim(lo - 1, None); ax.set_ylabel("PSNR (dB), mean ± std over seeds")
    ax.set_title(f"Ablations on Vimeo val ({ITERS} iterations each, identical budget)")
    fig.tight_layout(); fig.savefig(RES / "figures" / "ablations_psnr.png", dpi=130)


if __name__ == "__main__":
    sys.exit(main())
