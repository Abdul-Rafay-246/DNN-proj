"""Build every result figure of the IEEE report from saved results files.

    python report/make_figures.py            (from the repository root)

All numbers are read from results/; nothing is typed by hand. The only model inference is on VALIDATION triplets
(qualitative and failure panels), with the frozen final student; no test set is touched and nothing is tuned.
Outputs: report/figures/*.pdf (vector) + report/figures/numbers.json (every value quoted in the text).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

# ---- one visual language for every figure (matches the block diagrams)
NAVY, BLUE, LIGHT, ORANGE, GREY, GREEN, RED = "#1F3864", "#4472C4", "#DAE3F3", "#ED7D31", "#8C8C8C", "#70AD47", "#C00000"
COL = {"duplicate": "#BFBFBF", "average": GREY, "farneback": "#A5A5A5", "teacher": ORANGE, "student": BLUE, "slim": "#8FAADC"}
ONE, TWO = 3.45, 7.1                                         # IEEE column / page width (inches)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#404040", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
N = {}                                                      # numbers quoted in the report


def J(p):
    return json.loads((RES / p).read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def label_bars(ax, bars, fmt="{:.1f}", dy=0.25, size=6):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=size, color="#303030")


# ------------------------------------------------------------------ 1. motion statistics (data analysis)
def fig_motion():
    d = J("data_analysis.json")
    keys = [("vimeo_train", "Vimeo train"), ("vimeo_val", "Vimeo val"), ("vimeo_test", "Vimeo test"),
            ("davis_test", "DAVIS test"), ("snu_hard", "SNU Hard"), ("snu_extreme", "SNU Extreme"), ("skip_k3", "Skip $k$=3")]
    role = {"vimeo_train": LIGHT, "vimeo_val": LIGHT, "vimeo_test": "#9DC3E6", "davis_test": ORANGE,
            "snu_hard": ORANGE, "snu_extreme": ORANGE, "skip_k3": RED}
    fig, ax = plt.subplots(figsize=(ONE, 1.75))
    pct = [d[k]["motion_pct_diag"]["median"] for k, _ in keys]
    px = [d[k]["motion_px"]["median"] for k, _ in keys]
    bars = ax.bar(range(len(keys)), pct, color=[role[k] for k, _ in keys], edgecolor=NAVY, linewidth=0.5, width=0.7)
    for b_, v, p_ in zip(bars, pct, px):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.05, f"{v:.2f}%\n{p_:.1f} px", ha="center", va="bottom",
                fontsize=5.4, color="#303030", linespacing=0.95)
    ax.set_xticks(range(len(keys)), [n for _, n in keys], rotation=30, ha="right")
    ax.set_ylabel("median motion\n(% of image diagonal)"); ax.set_ylim(0, max(pct) * 1.32)
    ax.legend(handles=[Patch(fc=LIGHT, ec=NAVY, lw=.5, label="train / val"), Patch(fc="#9DC3E6", ec=NAVY, lw=.5, label="in-distr. test"),
                       Patch(fc=ORANGE, ec=NAVY, lw=.5, label="locked: source/res. shift"),
                       Patch(fc=RED, ec=NAVY, lw=.5, label="locked: motion shift")], loc="upper left", fontsize=5.8,
              handlelength=1.0, borderaxespad=0.1)
    N["motion"] = {k: {"px": d[k]["motion_px"]["median"], "diag": d[k]["motion_pct_diag"]["median"],
                       "n": d[k]["n_triplets_total"], "res": d[k]["resolutions"][:2]} for k, _ in keys}
    save(fig, "motion")


# ------------------------------------------------------------------ 2. main results across test sets
def fig_main():
    s = J("eval/summary.json")
    sets = [("vimeo_test", "Vimeo test\n(in-distribution)"), ("snu", "SNU-FILM\nHard+Extreme"), ("davis_test", "DAVIS test\n(12 clips)"), ("skip", "Skip-frame\n$k$=3")]
    meths = [("duplicate", "Duplicate"), ("average", "Average"), ("teacher", "RIFE teacher"), ("student_final_s0", "Our student")]
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 2.0), gridspec_kw={"width_ratios": [2.1, 1]})
    w = 0.2
    for j, (m, ml) in enumerate(meths):
        vals = [s[f"{m}__{k}"]["psnr"] for k, _ in sets]
        c = COL["student"] if "student" in m else COL.get(m, GREY)
        bars = axs[0].bar(np.arange(len(sets)) + (j - 1.5) * w, vals, w, color=c, edgecolor=NAVY, lw=0.4, label=ml)
        label_bars(axs[0], bars, dy=0.3, size=5.5)
    axs[0].set_xticks(range(len(sets)), [n for _, n in sets]); axs[0].set_ylabel("PSNR (dB)"); axs[0].set_ylim(14, 36.5)
    axs[0].legend(ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.13))
    # right: gap to teacher and margin over averaging
    gap = [s[f"student_final_s0__{k}"]["psnr"] - s[f"teacher__{k}"]["psnr"] for k, _ in sets]
    over = [s[f"student_final_s0__{k}"]["psnr"] - s[f"average__{k}"]["psnr"] for k, _ in sets]
    x = np.arange(len(sets))
    b1 = axs[1].bar(x - 0.19, over, 0.36, color=BLUE, edgecolor=NAVY, lw=.4, label="vs. average")
    b2 = axs[1].bar(x + 0.19, gap, 0.36, color=ORANGE, edgecolor=NAVY, lw=.4, label="vs. teacher")
    for b, v in zip(b1, over): axs[1].text(b.get_x() + b.get_width() / 2, v + 0.15, f"+{v:.2f}", ha="center", fontsize=5.6)
    for b, v in zip(b2, gap): axs[1].text(b.get_x() + b.get_width() / 2, v - 0.25, f"{v:.2f}", ha="center", va="top", fontsize=5.6)
    axs[1].axhline(0, color="#404040", lw=0.6); axs[1].set_xticks(x, ["Vimeo", "SNU", "DAVIS", "Skip"])
    axs[1].set_ylabel("student PSNR difference (dB)"); axs[1].set_ylim(-1.7, 9.2)
    axs[1].legend(loc="upper right")
    N["main"] = {k: {m: {x: s[f"{m}__{k}"][x] for x in ("psnr", "ssim", "lpips")} for m, _ in meths} for k, _ in sets}
    N["main_snu_modes"] = {m: s[f"{m}__snu"]["by_mode"] for m, _ in meths}
    save(fig, "main_results")


# ------------------------------------------------------------------ 3. ablations
def fig_ablations():
    df = pd.read_csv(RES / "ablations_runs.csv")
    order = [("base", "Base\n(Charb.+census)"), ("abl_loss_l1", "L1 only"), ("abl_no_distill", "No\ndistillation"),
             ("abl_crop128", "128$^2$\ncrops"), ("abl_no_aug", "No\naugmentation")]
    fig, ax = plt.subplots(figsize=(ONE, 1.85))
    base = df[df.config == "base"].val_psnr.mean()
    ax.axhspan(base - df[df.config == "base"].val_psnr.std(), base + df[df.config == "base"].val_psnr.std(), color=LIGHT, lw=0, zorder=0)
    ax.axhline(base, color=BLUE, lw=0.6, ls="--", zorder=1)
    stats = {}
    for i, (c, lab) in enumerate(order):
        v = df[df.config == c].val_psnr.values
        m, sd = v.mean(), v.std(ddof=1)
        stats[c] = {"mean": m, "sd": sd, "seeds": v.tolist(), "delta": m - base}
        col = GREEN if m - base > 0.1 else (RED if m - base < -0.1 else GREY)
        ax.errorbar(i, m, yerr=sd, fmt="D", ms=4.5, color=col, mec=NAVY, mew=.5, ecolor=NAVY, elinewidth=.8, capsize=2.5, zorder=3)
        ax.scatter(np.full(len(v), i) + np.array([-.12, 0, .12])[:len(v)], v, s=9, color="white", edgecolor=NAVY, lw=.5, zorder=4)
        ax.text(i, m + sd + 0.04, f"{m - base:+.2f}" if c != "base" else "ref.", ha="center", fontsize=6.3, color=col if c != "base" else NAVY)
    ax.set_xticks(range(len(order)), [l for _, l in order], fontsize=6.3); ax.set_ylabel("Vimeo val PSNR (dB)")
    ax.set_ylim(33.45, 34.15)
    N["ablations"] = stats
    save(fig, "ablations")


# ------------------------------------------------------------------ 4. efficiency: Pareto + recovery
def fig_efficiency():
    e = J("efficiency.json")["models"]
    short = {"RIFE teacher": "Teacher", "student w1.0": "F1.0", "student w0.75": "F0.75", "student w0.5": "F0.5",
             "w1.0 + 30% magnitude pruning": "P30", "w1.0 + 50% magnitude pruning": "P50",
             "slim w1.0": "S1.0", "slim w0.75": "S0.75", "slim w0.5": "S0.5"}
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 2.0), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    def kind(n):
        return "teacher" if "teacher" in n else ("slim" if n.startswith("slim") else ("pruned" if "magnitude" in n else "full"))
    color = {"teacher": ORANGE, "full": BLUE, "slim": GREEN, "pruned": GREY}
    marker = {"teacher": "*", "full": "o", "slim": "s", "pruned": "X"}
    for ax, xf, xl, logx in [(axs[0], lambda r: r["throughput_fps"]["1280x720_b8"], "throughput, 720p, batch 8 (frames/s)", False),
                             (axs[1], lambda r: r["params_M"], "parameters (M)", False)]:
        pts = [(xf(r), r["val_fp16"]["psnr"], n) for n, r in e.items()]
        hib = "frames/s" in xl
        dom = {n for c, p, n in pts if any(((c2 >= c) if hib else (c2 <= c)) and p2 >= p and (c2, p2) != (c, p) for c2, p2, _ in pts)}
        front = sorted((c, p) for c, p, n in pts if n not in dom)
        ax.plot(*zip(*front), "--", color=NAVY, lw=0.7, zorder=1)
        for c, p, n in pts:
            k = kind(n)
            ax.scatter(c, p, s=55 if k == "teacher" else 26, marker=marker[k], color=color[k] if n not in dom else "white",
                       edgecolor=color[k] if n in dom else NAVY, lw=0.8, zorder=3)
            off = {"F1.0": (4, 2), "P30": (4, -8), "P50": (4, -3), "S0.75": (4, -9), "F0.75": (4, 3), "S0.5": (-16, 4), "F0.5": (4, 2)}.get(short[n], (4, 3))
            if "parameters" in xl: off = {"F1.0": (-14, 4), "S1.0": (5, -7), "P30": (5, 3), "F0.75": (-17, 3), "S0.75": (5, -7), "F0.5": (5, 2), "S0.5": (5, -8)}.get(short[n], off)
            ax.annotate(short[n], (c, p), xytext=off, textcoords="offset points", fontsize=6.5, color="#404040")
        ax.set_xlabel(xl); ax.set_ylabel("val PSNR (dB)")
    axs[0].set_title("Pareto: quality vs speed", fontsize=8); axs[1].set_title("Pareto: quality vs size", fontsize=8)
    axs[1].legend(handles=[plt.Line2D([], [], marker=marker[k], ls="", color=color[k], mec=NAVY, label=l) for k, l in
                           [("teacher", "teacher"), ("full", "full head"), ("slim", "slim head"), ("pruned", "magnitude-pruned")]]
                  + [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, label="dominated (hollow)")], loc="lower right", fontsize=6)
    # recovery: pruned-only vs fine-tuned
    ws = ["student w1.0", "student w0.75", "student w0.5"]
    before = [e[w]["val_pruned_not_finetuned"]["psnr"] for w in ws]
    after = [e[w]["val_fp16"]["psnr"] for w in ws]
    x = np.arange(3)
    b1 = axs[2].bar(x - 0.19, before, 0.36, color=LIGHT, edgecolor=NAVY, lw=.5, label="pruned only")
    b2 = axs[2].bar(x + 0.19, after, 0.36, color=BLUE, edgecolor=NAVY, lw=.5, label="+ distill fine-tune")
    for i in range(3):
        axs[2].annotate(f"+{after[i] - before[i]:.1f}", (x[i] + 0.19, after[i] + 0.3), ha="center", fontsize=6, color=GREEN)
    axs[2].set_xticks(x, ["w1.0", "w0.75", "w0.5"]); axs[2].set_ylim(20, 41.5); axs[2].set_ylabel("val PSNR (dB)")
    axs[2].set_title("Distillation recovers pruning", fontsize=8); axs[2].legend(loc="upper center", fontsize=6, ncol=2, handlelength=1)
    N["efficiency"] = {short[n]: {"params": r["params_M"], "gflops": r["gflops_448x256"], "psnr": r["val_fp16"]["psnr"],
                                  "lpips": r["val_fp16"]["lpips"], "lat720_fp16": r["latency"]["1280x720_fp16"]["median_ms"],
                                  "lat720_fp32": r["latency"]["1280x720_fp32"]["median_ms"], "fps_b8": r["throughput_fps"]["1280x720_b8"],
                                  "cpu720": r["latency"]["1280x720_cpu_fp32"]["median_ms"], "psnr_fp32": r["val_fp32"]["psnr"],
                                  "psnr_pure16": r["val_psnr_pure_fp16"], "rho": r.get("uncertainty_spearman_val"),
                                  "mem720": r["peak_mem_MB_720p_fp16"]} for n, r in e.items()}
    N["recovery"] = dict(zip(["w1.0", "w0.75", "w0.5"], zip(before, after)))
    N["prune"] = J("prune_finetune.json")
    save(fig, "efficiency")


# ------------------------------------------------------------------ 5. frozen CPU comparison
def fig_cpu():
    t = J("course_cpu/vimeo_test_frozen/test_analysis.json")["means"]
    order = [("duplicate", "Duplicate"), ("average", "Average"), ("farneback", "Farnebäck flow"), ("slim", "Slim student"),
             ("student", "Full student"), ("student_policy", "Full + reject policy")]
    fig, axs = plt.subplots(1, 2, figsize=(ONE, 1.75), sharey=True, gridspec_kw={"wspace": 0.08})
    cmap = {"duplicate": "#BFBFBF", "average": GREY, "farneback": "#A5A5A5", "slim": GREEN, "student": BLUE, "student_policy": "#8FAADC"}
    y = np.arange(len(order))
    for ax, key, xl, lim, fmt in [(axs[0], "psnr", "PSNR (dB)", (20, 35.5), "{:.2f}"), (axs[1], "latency_ms", "CPU ms / midpoint", (0, 105), "{:.1f}")]:
        vals = [t[k][key] for k, _ in order]
        ax.barh(y, vals, 0.62, color=[cmap[k] for k, _ in order], edgecolor=NAVY, lw=.4)
        for yi, v in zip(y, vals):
            ax.text(v + (lim[1] - lim[0]) * 0.015, yi, fmt.format(v), va="center", fontsize=5.8)
        ax.set_xlim(*lim); ax.set_xlabel(xl); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, [l for _, l in order], fontsize=6.3); axs[0].invert_yaxis()
    a = J("course_cpu/vimeo_test_frozen/test_analysis.json")
    N["cpu"] = {k: t[k] for k, _ in order} | {"slim_lat_red": a["slim_latency_reduction_percent_vs_raw_full"],
                                              "slim_dpsnr": a["slim_psnr_delta_db_vs_raw_full"],
                                              "farn_dpsnr": a["farneback_psnr_delta_db_vs_raw_full"],
                                              "farn_lat_red": a["farneback_latency_reduction_percent_vs_raw_full"],
                                              "policy_dpsnr": a["existing_policy_vs_raw_full_psnr_delta_db"],
                                              "decisions": a["existing_policy_decisions"], "rejected_delta": a["rejected_mean_psnr_delta_vs_raw"],
                                              "rejected_worse": a["rejected_pairs_worsened_vs_raw"], "spearman": a["predicted_scale_vs_mae_spearman"],
                                              "adaptive_calls_avoided": a["adaptive_neural_calls_avoided"],
                                              "adaptive_lat": a["adaptive_latency_change_percent"], "bootstrap": a["group_bootstrap"]}
    save(fig, "cpu")


# ------------------------------------------------------------------ 6. uncertainty: sparsification, reliability, risk-coverage
def fig_uncertainty():
    v = J("uncertainty/vimeo_val.json"); te = np.load(RES / "uncertainty/vimeo_test_per_frame.npz")
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 1.95))
    c = v["curves"]; f = np.array(c["fracs"])
    ax = axs[0]
    ax.plot(f, c["frame_model"], color=BLUE, label=f"predicted $b$ (AUSE {v['ause_frame']:.5f})")
    ax.plot(f, c["frame_ensemble"], color=GREEN, ls="-.", label=f"3-seed ensemble ({v['ause_frame_ensemble']:.5f})")
    ax.plot(f, c["frame_oracle"], color=NAVY, ls="--", label="oracle (true error)")
    rnd = np.full_like(f, c["frame_model"][0]); ax.plot(f, rnd, color=GREY, ls=":", label="random order")
    ax.set_xlabel("fraction of frames removed (most uncertain first)"); ax.set_ylabel("MAE of remaining frames")
    ax.set_title("Sparsification (val)"); ax.legend(fontsize=5.8, loc="upper right", bbox_to_anchor=(1.0, 0.94))
    ax = axs[1]
    u, mae = te["u"], te["mae"]
    q = np.quantile(u, np.linspace(0, 1, 11)); bins = np.clip(np.digitize(u, q[1:-1]), 0, 9)
    pm = np.array([u[bins == k].mean() for k in range(10)]); om = np.array([mae[bins == k].mean() for k in range(10)])
    lim = max(pm.max(), om.max()) * 1.08
    ax.plot([0, lim], [0, lim], color=NAVY, ls="--", lw=.8, label="perfect calibration")
    ax.plot(pm, om, "o-", color=BLUE, ms=3.5, mec=NAVY, mew=.4, label="Vimeo test (10 bins)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel("predicted MAE (mean $b$)"); ax.set_ylabel("observed MAE")
    ax.set_title("Reliability of $b$ (test)"); ax.legend(fontsize=6, loc="upper left")
    ax = axs[2]
    tj = J("uncertainty/vimeo_test.json")["rejection"]["risk_coverage"]
    ax.plot(tj["coverage"], tj["psnr_accepted"], color=BLUE, label="keep most certain")
    ax.plot(tj["coverage"], tj["psnr_oracle"], color=NAVY, ls="--", label="oracle")
    ax.axhline(te["psnr"].mean(), color=GREY, ls=":", label="no rejection")
    cov80 = np.interp(0.8, tj["coverage"], tj["psnr_accepted"])
    ax.scatter([0.8], [cov80], color=ORANGE, zorder=4, s=18, edgecolor=NAVY, lw=.5)
    ax.annotate(f"80% coverage: +{cov80 - te['psnr'].mean():.2f} dB", (0.8, cov80), xytext=(0.03, 0.2), textcoords="axes fraction",
                fontsize=6, arrowprops=dict(arrowstyle="-", color=GREY, lw=.5))
    ax.set_xlabel("coverage (fraction of frames inserted)"); ax.set_ylabel("PSNR of kept frames (dB)")
    ax.set_title("Risk–coverage (test)"); ax.legend(fontsize=6, loc="upper right")
    N["unc_val"] = {k: v[k] for k in ("spearman_u_vs_mae", "spearman_ensemble_vs_mae", "ause_frame", "ause_frame_ensemble", "ause_pixel",
                                      "calibration_ratio_observed_over_predicted_mae", "shortcut_pixel_spearman_b_vs_gradient",
                                      "shortcut_pixel_spearman_b_vs_error")} | {"policy": v["policy"], "rejection": {k: v["rejection"][k] for k in v["rejection"] if k != "risk_coverage"}}
    N["unc_test_gain80"] = cov80 - te["psnr"].mean()
    save(fig, "uncertainty")


# ------------------------------------------------------------------ 7. decisions under shift
def fig_shift_decisions():
    sets = [("vimeo_test", "Vimeo test"), ("snu", "SNU-FILM"), ("davis_test", "DAVIS test"), ("skip", "Skip $k$=3")]
    fig, axs = plt.subplots(1, 2, figsize=(ONE, 1.9), gridspec_kw={"width_ratios": [1.35, 1]})
    ins, fl, rej, rho, rho_e, calib = [], [], [], [], [], []
    for k, _ in sets:
        d = J(f"uncertainty/{k}.json")
        fr = d["policy"]["fractions"]; ins.append(fr["insert"] * 100); fl.append(fr["flag"] * 100); rej.append(fr["reject"] * 100)
        rho.append(d["spearman_u_vs_mae"]); rho_e.append(d["spearman_ensemble_vs_mae"]); calib.append(d["calibration_ratio_observed_over_predicted_mae"])
    y = np.arange(len(sets))
    ax = axs[0]
    ax.barh(y, ins, color=BLUE, edgecolor=NAVY, lw=.4, label="insert")
    ax.barh(y, fl, left=ins, color="#FFC000", edgecolor=NAVY, lw=.4, label="insert + flag")
    ax.barh(y, rej, left=np.array(ins) + np.array(fl), color=RED, edgecolor=NAVY, lw=.4, label="not inserted")
    for i in range(len(sets)):
        ax.text(ins[i] / 2, i, f"{ins[i]:.0f}%", ha="center", va="center", fontsize=6, color="white")
        if rej[i] > 6: ax.text(ins[i] + fl[i] + rej[i] / 2, i, f"{rej[i]:.0f}%", ha="center", va="center", fontsize=6, color="white")
    ax.set_yticks(y, [n for _, n in sets]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("share of generated frames (%)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.4, handlelength=0.9, columnspacing=0.7); ax.grid(axis="y", visible=False)
    ax = axs[1]
    ax.barh(y - 0.18, rho, 0.34, color=BLUE, edgecolor=NAVY, lw=.4, label="head $b$")
    ax.barh(y + 0.18, rho_e, 0.34, color=GREEN, edgecolor=NAVY, lw=.4, label="3-seed ens.")
    ax.axvline(0.4, color=RED, ls="--", lw=.7); ax.text(0.42, -0.55, "target", fontsize=5.6, color=RED)
    ax.set_yticks(y, [""] * len(sets)); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Spearman $\\rho$(u, error)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.4, handlelength=0.9, columnspacing=0.7); ax.grid(axis="y", visible=False)
    N["shift_unc"] = {k: {"insert": i, "flag": f_, "reject": r, "rho": a, "rho_ens": b, "calib": c}
                      for (k, _), i, f_, r, a, b, c in zip(sets, ins, fl, rej, rho, rho_e, calib)}
    N["snu_modes_cov"] = J("uncertainty/snu.json").get("by_mode")
    save(fig, "shift_decisions")


# ------------------------------------------------------------------ 8. robustness stress tests
def fig_robustness():
    r = J("robustness_vimeo_val.json")["stress"]
    fam = [("blur", "Gaussian blur $\\sigma$", ["1", "2", "3"]), ("low_light", "Low light $\\gamma$", ["1.5", "2", "3"]),
           ("jpeg", "JPEG quality", ["50", "20", "10"]), ("noise", "Gaussian noise $\\sigma$", [".02", ".05", ".1"]),
           ("occlusion", "Occlusion (side frac.)", ["1/8", "1/4", "1/3"]), ("brightness", "Brightness change $\\times$", ["1.1", "1.25", "1.5"])]
    levels = {"blur": [1, 2, 3], "low_light": [1.5, 2.0, 3.0], "jpeg": [50, 20, 10], "noise": [0.02, 0.05, 0.1],
              "occlusion": [0.125, 0.25, 0.3333333333333333], "brightness": [1.1, 1.25, 1.5]}
    fig, axs = plt.subplots(1, 6, figsize=(TWO, 1.65), sharey=True)
    clean = r["clean@None"]
    for ax, (k, title, ticks) in zip(axs, fam):
        xs = [0, 1, 2, 3]
        for m, c, lab in [("student", BLUE, "student"), ("teacher", ORANGE, "teacher"), ("average", GREY, "average")]:
            ys = [clean[m]] + [r[f"{k}@{l}"][m] for l in levels[k]]
            ax.plot(xs, ys, "o-", color=c, ms=2.6, lw=1, label=lab, mec=NAVY if m == "student" else c, mew=.3)
        ax2 = ax.twinx()
        ax2.bar(xs, [clean["u"]] + [r[f"{k}@{l}"]["u"] for l in levels[k]], 0.5, color=LIGHT, edgecolor="#9DC3E6", lw=.4, zorder=0)
        ax2.set_ylim(0, 0.12); ax2.tick_params(axis="y", labelsize=5.5, colors="#5B7DB1"); ax2.grid(False)
        ax2.spines["right"].set_visible(k == "brightness"); ax2.set_yticks([0, 0.02, 0.04, 0.06] if k == "brightness" else [])
        if k != "brightness": ax2.set_yticklabels([])
        else: ax2.set_ylabel("mean $b$ (bars)", fontsize=6, color="#5B7DB1")
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax.set_xticks(xs, ["clean"] + ticks, fontsize=5.8, rotation=0); ax.set_title(title, fontsize=7)
    axs[0].set_ylabel("PSNR (dB)"); axs[1].legend(fontsize=5.8, loc="upper right")
    fig.subplots_adjust(wspace=0.12)
    N["robust"] = {k: {m: r[k][m] for m in ("student", "teacher", "average", "u", "flag_rate", "reject_rate")} for k in r}
    N["ood"] = J("robustness_vimeo_val.json")["ood"]
    N["ood_test"] = J("robustness_vimeo_test.json")["ood"]
    N["robust_test_clean"] = J("robustness_vimeo_test.json")["stress"]["clean@None"]
    save(fig, "robustness")


# ------------------------------------------------------------------ 9. QC: confusion (ID vs shift) + reliability
def fig_qc():
    q = J("qc/qc_results_final.json")
    cls = ["clean", "frozen", "blur", "compr.", "glitch"]
    fig, axs = plt.subplots(1, 3, figsize=(TWO, 2.05), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, key, title in [(axs[0], "test_id", "QC in-distribution (Vimeo test)"), (axs[1], "shift_snu", "QC shifted (SNU, unseen codecs/blur)")]:
        cm = np.array(q[key]["confusion"], float); rn = cm / cm.sum(1, keepdims=True)
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6.3, color="white" if rn[i, j] > .55 else "#303030")
        ax.set_xticks(range(5), cls, rotation=35, fontsize=6); ax.set_yticks(range(5), cls, fontsize=6)
        ax.set_xlabel("predicted"); ax.set_title(f"{title}\nmacro-F1 {q[key]['macro_f1']:.3f}, high-cost recall {q[key]['high_cost_recall']:.3f}", fontsize=6.8)
        ax.grid(False)
    axs[0].set_ylabel("true")
    ax = axs[2]
    names = ["val", "ID test", "shift"]
    eb = [q["val"]["ece_before_T"], q["test_id"]["ece_before_T"], q["shift_snu"]["ece_before_T"]]
    ea = [q["val"]["ece_after_T"], q["test_id"]["ece_after_T"], q["shift_snu"]["ece_after_T"]]
    x = np.arange(3)
    b1 = ax.bar(x - 0.19, eb, 0.36, color=LIGHT, edgecolor=NAVY, lw=.5, label="before $T$")
    b2 = ax.bar(x + 0.19, ea, 0.36, color=BLUE, edgecolor=NAVY, lw=.5, label=f"after $T$={q['calibration']['temperature']:.2f}")
    ax.axhline(0.10, color=RED, ls="--", lw=.8); ax.text(-0.45, 0.103, "target ECE $\\leq$ 0.10", fontsize=6, color=RED)
    for bars in (b1, b2):
        for bb in bars: ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.003, f"{bb.get_height():.3f}", ha="center", fontsize=5.5)
    ax.set_xticks(x, names); ax.set_ylabel("ECE (15 bins)"); ax.set_ylim(0, 0.19); ax.set_title("QC calibration", fontsize=7)
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, 0.92))
    fig.subplots_adjust(wspace=0.45)
    N["qc"] = {k: {kk: q[k][kk] for kk in ("acc", "macro_f1", "high_cost_recall", "ece_before_T", "ece_after_T", "coverage_at_threshold",
                                           "accuracy_of_accepted", "recall_per_class")} for k in ("val", "test_id", "shift_snu")}
    N["qc_cal"] = q["calibration"]; N["qc_comp"] = q["comparison_val"]
    save(fig, "qc")


# ------------------------------------------------------------------ 10. repair guards trade-off
def fig_repair():
    agg = pd.read_csv(RES / "course_cpu/class_evidence_aggregate.csv").set_index("method")
    order = [("original", "No guards"), ("uncertainty_veto_only", "Uncertainty\nveto"), ("repair_veto_only", "Evidence\nguard"), ("adaptive", "Both\nguards")]
    fig, ax = plt.subplots(figsize=(ONE, 1.35))
    x = np.arange(len(order))
    h = [agg.loc[k, "harmful_clean_edits"] for k, _ in order]; g = [agg.loc[k, "improved_bad_frames"] for k, _ in order]
    b1 = ax.bar(x - 0.19, h, 0.36, color=RED, edgecolor=NAVY, lw=.4, label="harmful edits of clean frames (of 63)")
    b2 = ax.bar(x + 0.19, g, 0.36, color=GREEN, edgecolor=NAVY, lw=.4, label="defects improved (of 9)")
    for bars in (b1, b2):
        for bb in bars: ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.08, int(bb.get_height()), ha="center", fontsize=6.5)
    ax.set_xticks(x, [l for _, l in order]); ax.set_ylabel("frames"); ax.set_ylim(0, 7.8); ax.legend(loc="upper right", fontsize=6)
    N["repair"] = agg.to_dict(orient="index")
    save(fig, "repair")


# ------------------------------------------------------------------ 11/12. qualitative + failure panels (VALIDATION inference)
def fig_panels():
    import torch
    from torchvision.utils import flow_to_image
    from src.analysis_common import FINAL_MODEL, run
    from src.datasets import open_split
    from src.models.student import load_student
    from src.models.teacher import RIFETeacher
    from src.utils import get_device
    dev = get_device()
    ds = open_split("vimeo_val")
    st = load_student(ROOT / FINAL_MODEL, dev)
    te = RIFETeacher().to(dev)
    taus = J("uncertainty_tau.json")

    def infer(i):
        it = ds[i]
        i0, gt, i1 = (it[k][None].to(dev) for k in ("i0", "gt", "i1"))
        o = run(st, i0, i1)
        with torch.no_grad():
            t = te(i0, i1)["pred"].float().clamp(0, 1)
        to = lambda x: x[0].permute(1, 2, 0).float().cpu().numpy()
        psnr = lambda a, b: float(10 * np.log10(1 / max(((a - b) ** 2).mean(), 1e-10)))
        P, G, I0, I1, T = to(o["pred"]), to(gt), to(i0), to(i1), to(t)
        return dict(i0=I0, i1=I1, gt=G, pred=P, teacher=T, avg=(I0 + I1) / 2, err=np.abs(P - G).mean(2),
                    b=o["b"][0, 0].cpu().numpy(), flow=flow_to_image(o["flow"][0, :2].cpu()).permute(1, 2, 0).numpy(),
                    mask=o["mask"][0, 0].cpu().numpy(), psnr=psnr(P, G), psnr_t=psnr(T, G), psnr_a=psnr((I0 + I1) / 2, G),
                    u=float(o["b"].mean()))

    # qualitative: among 200 fixed val samples whose student PSNR >= 33 dB (typical, not cherry-picked failures),
    # the one with the most spatially varied motion (largest std of flow magnitude), so flow and mask are informative
    rng = np.random.default_rng(0); cand = rng.permutation(len(ds))[:200]
    best, bi = -1, None
    for i in cand:
        it = ds[int(i)]
        i0, gt, i1 = (it[k][None].to(dev) for k in ("i0", "gt", "i1"))
        o = run(st, i0, i1)
        p = float(10 * torch.log10(1 / ((o["pred"] - gt) ** 2).mean()))
        g = float(o["flow"][0, :2].norm(dim=0).std())
        if p >= 33 and g > best: best, bi = g, int(i)
    q = infer(bi)
    fig, axs = plt.subplots(2, 4, figsize=(TWO, 2.55))
    panels = [(q["avg"], f"Input overlay (I$_0$+I$_1$)/2\naverage: {q['psnr_a']:.2f} dB"), (q["gt"], "Ground truth (middle frame)"),
              (q["teacher"], f"RIFE teacher: {q['psnr_t']:.2f} dB"), (q["pred"], f"Our student: {q['psnr']:.2f} dB"),
              (q["flow"], "Student flow t$\\rightarrow$0 (color = direction)"), (q["mask"], "Blend mask (bright = I$_0$)"),
              (q["err"], "|error| of student"), (q["b"], f"Predicted error scale $b$ (u = {q['u']:.4f})")]
    for ax, (im, t) in zip(axs.flat, panels):
        kw = {}
        if im.ndim == 2: kw = {"cmap": "magma" if "error" in t or "scale" in t else "gray", "vmin": 0, "vmax": (0.2 if "error" in t and "scale" not in t else (np.quantile(im, .99) if "scale" in t else 1))}
        ax.imshow(np.clip(im, 0, None) if im.ndim == 3 else im, **kw); ax.set_title(t, fontsize=6.5); ax.axis("off")
    N["qualitative"] = {"idx": bi, "psnr": q["psnr"], "teacher": q["psnr_t"], "avg": q["psnr_a"], "u": q["u"]}
    save(fig, "qualitative")

    # failure cases (validation, from results/explain/vimeo_val.json): 5 distinct mechanisms
    cases = [(290, "A: repetitive stripes + disocclusion"), (587, "B: fast thin limbs"), (254, "C: moving lower-third graphic"),
             (58, "D: changing dial digits (missed)"), (406, "E: specular jacket vs busy wall")]
    fig, axs = plt.subplots(len(cases), 4, figsize=(TWO, 4.4))
    for r_, (i, name) in enumerate(cases):
        c = infer(i)
        dec = "reject" if c["u"] > taus["tau_reject"] else ("flag" if c["u"] > taus["tau"] else "insert")
        for j, (im, t) in enumerate([(c["gt"], "ground truth"), (c["pred"], f"student {c['psnr']:.1f} dB"),
                                     (c["err"], "|error|"), (c["b"], f"uncertainty $b$  ->  {dec}")]):
            ax = axs[r_, j]
            kw = {"cmap": "magma", "vmin": 0, "vmax": 0.3} if j == 2 else ({"cmap": "magma", "vmin": 0, "vmax": np.quantile(c["b"], .995)} if j == 3 else {})
            ax.imshow(np.clip(im, 0, 1) if j < 2 else im, **kw); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values(): sp.set_visible(False)
            ax.set_title((name if j == 0 else t) if r_ > 0 else (name + "\n" + t if j == 0 else t), fontsize=6.3, pad=2,
                         loc="left" if j == 0 else "center", color=NAVY if j == 0 else "black")
        N.setdefault("failures", {})[name] = {"idx": i, "psnr": c["psnr"], "u": c["u"], "decision": dec}
    fig.subplots_adjust(wspace=0.03, hspace=0.25)
    save(fig, "failures")


# ------------------------------------------------------------------ 12b. from-scratch baseline vs pruned initialization
def fig_scratch():
    import zipfile
    z = zipfile.ZipFile(RES / "archive" / "development_history.zip")
    dev = json.loads(z.read("results/dev_runs/summary_dev.json"))
    s = J("eval/summary.json")
    rows = [("Dupl.", s["duplicate__davis_val"]["psnr"], "#BFBFBF", ""), ("Avg.", s["average__davis_val"]["psnr"], GREY, ""),
            ("Scratch\nCharb.+cen.", dev["student_base_s0__val"]["psnr"], "#F4B183", "0.25 px"),
            ("Scratch\nL1", dev["student_abl_loss_l1_s0__val"]["psnr"], "#F4B183", ""),
            ("Scratch\n+flow KD", dev["student_verify_flowdistill__val"]["psnr"], "#F4B183", "0.20 px"),
            ("Pruned\nw0.5", dev["student_verify_w0.5__val"]["psnr"], "#8FAADC", "4.7 px"),
            ("Pruned\nw1.0", dev["student_verify_w1.0__val"]["psnr"], BLUE, "5.7 px"),
            ("Teacher", s["teacher__davis_val"]["psnr"], ORANGE, "7.15 px")]
    fig, ax = plt.subplots(figsize=(ONE, 1.85))
    x = np.arange(len(rows))
    bars = ax.bar(x, [r[1] for r in rows], 0.68, color=[r[2] for r in rows], edgecolor=NAVY, lw=.45)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, r[1] + 0.25, f"{r[1]:.1f}", ha="center", fontsize=6.3)
        if r[3]: ax.text(b.get_x() + b.get_width() / 2, 18.6, r[3], ha="center", fontsize=5.8, color="white" if r[2] in (BLUE, ORANGE) else NAVY)
    ax.axhline(s["average__davis_val"]["psnr"], color=GREY, ls="--", lw=.7)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=6); ax.set_ylim(18, 29.5); ax.set_ylabel("DAVIS val PSNR (dB)")
    ax.text(len(rows) - 0.5, 18.25, "mean flow", fontsize=5.6, ha="right", color=NAVY, va="bottom") if False else None
    N["scratch"] = {r[0].replace("\n", " "): r[1] for r in rows}
    save(fig, "scratch")


# ------------------------------------------------------------------ 13. QC Grad-CAM (VALIDATION, fixed QC val set)
def fig_gradcam():
    import torch
    from src.attribution import gradcam
    from src.qc_data import CLASSES, MEAN, STD
    from src.qc_eval import fixed_set, load
    from src.train_qc import VAL_N, VAL_SEED
    from src.utils import get_device
    dev = get_device()
    model = load(J("qc/calibration.json")["model"], dev).float()
    X, Y = fixed_set("vimeo_val", VAL_N, VAL_SEED)
    want = [("frozen", 0), ("blur", 0), ("compression", 0), ("glitch", 0), ("glitch", 2), ("glitch", 1)]
    fig, axs = plt.subplots(2, len(want), figsize=(TWO, 2.0))
    for j, (c, k) in enumerate(want):
        ci = CLASSES.index(c)
        i = int((Y == ci).nonzero().flatten()[k])
        cam = gradcam(model, X[i].to(dev), ci)
        img = np.clip(X[i][:3].permute(1, 2, 0).numpy() * STD + MEAN, 0, 1)
        with torch.no_grad():
            p = torch.softmax(model(X[i][None].to(dev)).float() / J("qc/calibration.json")["temperature"], 1)[0]
        sub = {3: "glitch: blocks", 4: "glitch: tearing", 5: "glitch: channel shift"}.get(j, c)
        axs[0, j].imshow(img); axs[0, j].set_title(f"{sub}\np = {float(p[ci]):.2f}", fontsize=6.3)
        axs[1, j].imshow(img); axs[1, j].imshow(cam, cmap="jet", alpha=0.45)
        for a in axs[:, j]:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values(): sp.set_visible(False)
    axs[0, 0].set_ylabel("input crop", fontsize=6.5); axs[1, 0].set_ylabel("Grad-CAM", fontsize=6.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    save(fig, "gradcam")


if __name__ == "__main__":
    for f in (fig_motion, fig_main, fig_ablations, fig_efficiency, fig_cpu, fig_uncertainty, fig_shift_decisions,
              fig_robustness, fig_qc, fig_repair, fig_panels, fig_gradcam, fig_scratch):
        f()
    # extra values quoted in the text
    s = J("eval/summary.json")
    N["val"] = {m: s[f"{m}__vimeo_val"] for m in ("duplicate", "average", "teacher", "student_final_s0") if f"{m}__vimeo_val" in s}
    N["final_metrics"] = J("runs/final_s0/metrics.json")
    N["taus"] = J("uncertainty_tau.json")
    N["explain"] = {k: J(f"explain/{k}.json")["shortcut_region_psnr"] for k in ("vimeo_val", "vimeo_test", "snu", "davis_test", "skip")}
    N["schedule_check"] = J("schedule_check.json")
    (OUT / "numbers.json").write_text(json.dumps(N, indent=1, default=float))
    print("numbers ->", OUT / "numbers.json")
