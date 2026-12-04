"""Export report figures from saved experiments; never run models or Git commands.

    python scripts/visualize_new_run.py --routing results/course_cpu/my_run \
        --repairs results/course_cpu/repair_s20 results/course_cpu/repair_s21 \
        --output results/report_figures/my_run

All extra evidence sources are opt-in so archived training/GPU results are not
silently mixed into a new CPU run. Every figure is saved as PNG and vector PDF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ["duplicate", "average", "farneback", "student", "slim", "student_policy",
           "adaptive", "no_static", "global_only", "no_cut", "no_uncertainty"]
LABELS = dict(zip(METHODS, ["Duplicate", "Average", "Farneback", "Full student (raw)",
                          "Slim student (raw)", "Existing policy", "Adaptive policy",
                          "Without static shortcut", "Global-only static check",
                          "Without cut guard", "Without uncertainty rejection"]))
CONDITIONS = ["static", "slow", "translation", "small_object", "rotation", "occlusion",
              "cut", "noise", "blur", "low_light", "jpeg"]
TRAINING = ["base", "abl_loss_l1", "abl_no_distill", "abl_crop128", "abl_no_aug"]
TRAIN_LABELS = dict(zip(TRAINING, ["Baseline", "L1 / no census", "No distillation",
                                 "128px crops", "No augmentation"]))
BASELINES = ["duplicate", "average", "farneback", "teacher", "student_final_s0",
             "student_final_slim_w075_s0"]


def seed_summary(frame, metric):
    """Equal weight per seed after averaging cases; SD is across seed means."""
    means = frame.groupby(["method", "seed"])[metric].mean()
    return means.groupby("method").agg(["mean", "std", "count"])


def pareto_mask(quality, cost):
    """True for nondominated points; exact ties do not dominate one another."""
    quality, cost = np.asarray(quality), np.asarray(cost)
    return np.array([not np.any((quality >= q) & (cost <= c) & ((quality > q) | (cost < c)))
                     for q, c in zip(quality, cost)])


def paired_psnr(frame, candidate, reference):
    """Align examples by identity before computing a candidate's PSNR gain."""
    paired = frame[frame.method.isin([candidate, reference])].pivot(index="case", columns="method", values="psnr")
    if not {candidate, reference}.issubset(paired.columns) or paired[[candidate, reference]].isna().any().any():
        raise ValueError("paired quality requires matching candidate/reference cases")
    return paired[candidate] - paired[reference]


def group_bootstrap(delta, groups, repeats=2000, seed=0):
    """Pair-weighted mean CI, resampling whole source groups with replacement."""
    joined = pd.DataFrame({"delta": delta, "group": groups})
    if joined.empty or joined.isna().any().any():
        raise ValueError("group bootstrap requires a group and delta for every case")
    sums = joined.groupby("group").delta.agg(["sum", "size"])
    point = float(joined.delta.mean())
    if len(sums) < 2:
        return {"mean_delta_db": point, "lower_95": np.nan, "upper_95": np.nan, "groups": len(sums), "pairs": len(joined)}
    draws = np.random.default_rng(seed).integers(0, len(sums), (repeats, len(sums)))
    means = sums["sum"].to_numpy()[draws].sum(axis=1) / sums["size"].to_numpy()[draws].sum(axis=1)
    low, high = np.quantile(means, [.025, .975])
    return {"mean_delta_db": point, "lower_95": float(low), "upper_95": float(high),
            "groups": len(sums), "pairs": len(joined)}


def source_group_figures(report, frame, meta, ids_path):
    ids = report.read_json(ids_path)["ids"]
    expected = meta.get("dataset_sha256", {}).get("ids.json")
    if expected and report.sources[-1]["sha256"] != expected:
        raise ValueError("case IDs do not match the evaluated cache hash")
    mapping = {}
    for case in frame.case.unique():
        match = re.search(r"_idx(\d+)$", case)
        if not match or int(match[1]) >= len(ids):
            raise ValueError("case ID cannot be mapped to the supplied natural-cache IDs")
        mapping[case] = ids[int(match[1])].split("/")[0]
    groups = pd.Series(mapping, name="source_group")
    report.table(groups.to_frame(), "routing_case_groups")
    grouped = frame.assign(source_group=frame.case.map(mapping)).groupby(["method", "source_group"]).agg(
        pairs=("psnr", "size"), psnr=("psnr", "mean"), ssim=("ssim", "mean"))
    report.table(grouped, "routing_source_group_scores")
    methods = set(frame.method)
    comparisons = [(a, b) for a, b in [("farneback", "student"), ("slim", "student"),
                                      ("adaptive", "student_policy"), ("student_policy", "student")]
                   if a in methods and b in methods]
    if not comparisons:
        return
    summaries = []
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for y, (candidate, reference) in enumerate(comparisons):
        result = group_bootstrap(paired_psnr(frame, candidate, reference), groups)
        summaries.append({"candidate": candidate, "reference": reference, **result})
        point, low, high = result["mean_delta_db"], result["lower_95"], result["upper_95"]
        if np.isfinite(low) and np.isfinite(high):
            ax.hlines(y, low, high, color="#087e8b", linewidth=3)
        ax.scatter(point, y, color="#c84b31", zorder=3)
    ax.axvline(0, color="grey", ls="--", linewidth=1)
    ax.set_yticks(range(len(comparisons)), [f"{LABELS[a]} minus {LABELS[b]}" for a, b in comparisons])
    ax.invert_yaxis()
    ax.set(xlabel="Paired PSNR gain (dB; positive favours first method)",
           title=f"Mean gains and source-group bootstrap intervals ({groups.nunique()} groups)")
    ax.grid(axis="x", alpha=.2)
    report.table(pd.DataFrame(summaries), "routing_source_group_bootstrap")
    report.save(fig, "routing_source_group_bootstrap", "Dots are pair-weighted mean differences. Bars are percentile 95% intervals from 2,000 resamples of whole source-video groups with replacement, fixed random seed 0. Each sampled group keeps all its evaluated triplets. These intervals describe test-group sampling variation, not training-seed variation, calibrated prediction uncertainty, or new-domain generalization. Fewer than two groups gives no interval. No model or policy settings are selected from these diagnostics.")


def detailed_routing_figures(report, frame, meta):
    """Show individual-example variation without inventing training-seed error bars."""
    methods = [m for m in ["duplicate", "average", "farneback", "student", "slim", "student_policy", "adaptive"]
               if m in set(frame.method)]
    colors = dict(zip(methods, plt.get_cmap("tab10")(np.linspace(0, .9, len(methods)))))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    quantiles = []
    for method in methods:
        group = frame[frame.method == method]
        for ax, metric, label in zip(axes, ["psnr", "ssim", "latency_ms"],
                                     ["PSNR (dB)", "SSIM", "Uncached latency (ms)"]):
            values = np.sort(group[metric].dropna().to_numpy())
            if len(values):
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                        label=LABELS[method], color=colors[method],
                        linestyle="--" if method in ("student_policy", "adaptive") else "-")
                for q in (.01, .05, .25, .5, .75, .95, .99):
                    quantiles.append({"method": method, "metric": metric, "quantile": q,
                                      "value": float(np.quantile(values, q)), "n": len(values)})
            ax.set(xlabel=label, ylabel="Fraction of evaluated pairs at or below value", ylim=(0, 1.02))
            ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Per-example distributions — {meta['arguments']['split']}")
    report.table(pd.DataFrame(quantiles), "routing_example_quantiles")
    report.save(fig, "routing_example_distributions", "Empirical cumulative distributions, not confidence intervals. Higher PSNR/SSIM is preferable; lower latency is preferable. Quality uses all examples; latency uses only measured uncached pairs. Overlapping lines can represent identical emitted outputs. Timing repeats are summarized by their pair median.")

    comparisons = [("farneback", "student"), ("slim", "student"),
                   ("adaptive", "student_policy"), ("student_policy", "student")]
    comparisons = [(a, b) for a, b in comparisons if a in methods and b in methods]
    if comparisons:
        fig, axes = plt.subplots(1, len(comparisons), figsize=(4 * len(comparisons), 4.4), squeeze=False, layout="constrained")
        wide = frame.pivot(index="case", columns="method", values="psnr")
        summaries, deltas = [], {}
        for ax, (candidate, reference) in zip(axes[0], comparisons):
            delta = paired_psnr(frame, candidate, reference)
            deltas[f"{candidate}_minus_{reference}"] = delta
            wins, ties, losses = int((delta > 1e-6).sum()), int((delta.abs() <= 1e-6).sum()), int((delta < -1e-6).sum())
            summaries.append({"candidate": candidate, "reference": reference, "n": len(delta),
                              "mean_delta_db": delta.mean(), "median_delta_db": delta.median(),
                              "worst_delta_db": delta.min(), "best_delta_db": delta.max(),
                              "wins": wins, "ties": ties, "losses": losses})
            ax.scatter(wide[reference], wide[candidate], s=7, alpha=.18, rasterized=True)
            low = float(min(wide[reference].min(), wide[candidate].min())) - .5
            high = float(max(wide[reference].max(), wide[candidate].max())) + .5
            ax.plot([low, high], [low, high], "--", color="black", linewidth=.8)
            ax.set(xlim=(low, high), ylim=(low, high), xlabel=LABELS[reference] + " PSNR (dB)",
                   ylabel=LABELS[candidate] + " PSNR (dB)")
            ax.text(.03, .97, f"Mean gain: {delta.mean():+.3f} dB\nWin / tie / loss: {wins} / {ties} / {losses}",
                    transform=ax.transAxes, va="top", fontsize=8, bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
            ax.grid(alpha=.15)
        report.table(pd.DataFrame(summaries), "routing_paired_psnr_summary")
        report.table(pd.DataFrame(deltas), "routing_paired_psnr_deltas")
        report.save(fig, "routing_paired_quality", "Every dot compares the same triplet, joined by case identity. Above the diagonal favours the vertical-axis method. Win/tie/loss uses 1e-6 dB tolerance; counts are descriptive, not independent training trials or a significance test. Dense point clouds are rasterized within the PDF to keep file sizes manageable.")

    if "student" not in methods or "student_policy" not in methods or "u" not in frame:
        return
    raw = frame[frame.method == "student"].set_index("case")
    policy = frame[frame.method == "student_policy"].set_index("case")
    if raw.u.isna().any() or "mae" not in raw:
        return
    joined = raw[["u", "mae", "psnr", "ssim"]].join(policy[["decision", "psnr", "ssim"]], rsuffix="_policy")
    joined["uncertainty_bin"] = pd.qcut(joined.u, q=min(10, joined.u.nunique()), duplicates="drop")
    bins = joined.groupby("uncertainty_bin", observed=True).agg(
        predicted_mae=("u", "mean"), observed_mae=("mae", "mean"), pairs=("mae", "size"))
    report.table(bins, "routing_uncertainty_bins")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    heat = axes[0].hexbin(joined.u, joined.mae, gridsize=30, mincnt=1, bins="log", cmap="viridis")
    fig.colorbar(heat, ax=axes[0], label="Pairs (log colour scale)")
    axes[1].plot(bins.predicted_mae, bins.observed_mae, "o-", color="#087e8b")
    for ax in axes:
        high = float(max(joined.u.max(), joined.mae.max()))
        ax.plot([0, high], [0, high], "--", color="grey", linewidth=.8, label="Predicted = observed MAE")
        ax.set(xlabel="Mean predicted Laplace scale u", ylabel="Observed raw-output MAE", xlim=(0, high), ylim=(0, high))
        ax.grid(alpha=.15)
    axes[0].set_title("Individual examples")
    axes[1].set_title("Equal-count uncertainty bins")
    axes[1].legend(fontsize=8)
    report.save(fig, "routing_uncertainty_error", "Diagnostic association between mean Laplace scale and actual raw-student MAE (RGB in [0,1]). The right panel averages within quantile bins, with counts in CSV. This is a scale-versus-error diagnostic, not classification ECE, a probability guarantee, or a fitted test-set calibration. No thresholds are changed.")

    decisions = [name for name in ("insert", "flag", "reject") if name in set(joined.decision)]
    decision_stats = joined.groupby("decision").agg(
        pairs=("psnr", "size"), raw_psnr=("psnr", "mean"), emitted_psnr=("psnr_policy", "mean"),
        raw_ssim=("ssim", "mean"), emitted_ssim=("ssim_policy", "mean")).reindex(decisions)
    report.table(decision_stats, "routing_frozen_rejection_impact")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    labels = {"insert": "Insert", "flag": "Insert + flag", "reject": "Reject + duplicate"}
    for ax, metric in zip(axes, ("psnr", "ssim")):
        x = np.arange(len(decisions))
        ax.bar(x - .18, decision_stats["raw_" + metric], width=.36, label="Raw neural prediction", color="#087e8b")
        ax.bar(x + .18, decision_stats["emitted_" + metric], width=.36, label="Existing policy output", color="#c84b31")
        ax.set_xticks(x, [f"{labels[d]}\nn={int(decision_stats.loc[d, 'pairs'])}" for d in decisions])
        ax.set(ylabel=metric.upper() + (" (dB)" if metric == "psnr" else ""), title="Frozen decision groups")
        ax.grid(axis="y", alpha=.15)
    axes[-1].legend(fontsize=8)
    report.save(fig, "routing_frozen_rejection_impact", "Comparison within the existing policy's frozen insert/flag/reject groups. A flag still emits the neural midpoint; rejection emits the preceding endpoint. Raw and emitted scores use exactly the same cases within each group. This diagnoses the chosen rejection policy and does not retune it on test results. QC-requested input repairs are outside this comparison.")


def aggregate_repairs(records):
    """Pool actual frame counts, rather than averaging clip-level percentages."""
    rows = []
    for policy, frame in records.groupby("policy", sort=False):
        clean, defects = frame[~frame.defective], frame[frame.defective]
        edits = frame[frame.edited]
        rows.append({"policy": policy, "clean_frames": len(clean), "defect_frames": len(defects),
                     "harmful_clean_edits": int(clean.harmful_edit.sum()),
                     "improved_defects": int(defects.improved.sum()),
                     "clean_harmful_edit_rate": clean.harmful_edit.mean() if len(clean) else np.nan,
                     "defect_improvement_rate": defects.improved.mean() if len(defects) else np.nan,
                     "defect_edit_recall": defects.edited.mean() if len(defects) else np.nan,
                     "edit_precision_for_known_defects": edits.defective.mean() if len(edits) else np.nan})
    return pd.DataFrame(rows).set_index("policy")


class Report:
    def __init__(self, output):
        self.output = output
        self.sources, self.figures, self.notes = [], [], []

    def source(self, path):
        path = Path(path)
        content = path.read_bytes()
        self.sources.append({"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest()})
        return content

    def read_json(self, path):
        return json.loads(self.source(path))

    def read_csv(self, path):
        self.source(path)
        return pd.read_csv(path)

    def save(self, fig, name, caption):
        fig.savefig(self.output / f"{name}.png", dpi=220, bbox_inches="tight")
        fig.savefig(self.output / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        self.figures.append({"name": name, "caption": caption})

    def table(self, frame, name):
        frame.to_csv(self.output / f"{name}.csv")

    def finish(self):
        (self.output / "figure_manifest.json").write_text(json.dumps(
            {"sources": self.sources, "figures": self.figures, "notes": self.notes}, indent=2) + "\n")
        lines = ["# Report figure captions", "", "Use the PDF figures in LaTeX and PNGs in slides.", ""]
        for item in self.figures:
            lines += [f"## {item['name']}", "", item["caption"], ""]
        lines += ["## Interpretation and provenance", "", *[f"- {n}" for n in self.notes]]
        (self.output / "CAPTIONS.md").write_text("\n".join(lines) + "\n")


def routing_figures(report, directory, case_ids=None):
    meta = report.read_json(directory / "manifest.json")
    df = report.read_csv(directory / "per_pair.csv")
    needed = {"method", "seed", "condition", "psnr", "ssim", "latency_ms", "neural_calls", "decision", "route"}
    if df.empty or not needed.issubset(df.columns):
        raise ValueError("routing CSV is empty or lacks required columns")
    if df.duplicated(["case", "method"]).any():
        raise ValueError("duplicate case/method records would bias the report")
    if meta.get("status") != "complete":
        raise ValueError("routing experiment is incomplete; finish it before exporting")
    methods = [m for m in METHODS if m in set(df.method)]
    methods += sorted(set(df.method) - set(methods))
    if not (df.groupby("case").method.nunique() == len(methods)).all():
        raise ValueError("methods were not evaluated on the same cases")
    nontrivial = df[~df.condition.isin(["static", "cut"])]
    if nontrivial.empty:
        raise ValueError("no nonstatic/noncut cases available for the primary comparison")
    colors = plt.get_cmap("tab20")(np.linspace(0, .95, len(methods)))
    arguments = meta.get("arguments", {})
    dimensions = f"{arguments.get('width', '?')}x{arguments.get('height', '?')}" if arguments.get("split") == "synthetic" else "cached native resolution"
    context = (f"{meta.get('device', 'unknown')}; threads={meta.get('threads', '?')}; "
               f"split={arguments.get('split', '?')}; {dimensions}")
    scope = ("Static and cut fixtures excluded; actual emitted fallbacks are scored." if arguments.get("split") == "synthetic"
             else "All supplied natural triplets included; actual emitted fallbacks are scored.")
    if meta.get("fast_quality"):
        scope += (f" Quality covers {meta.get('cases', '?')} pairs; uncached latency covers "
                  f"{meta.get('timing_subset_cases', '?')} fixed sampled pairs. "
                  "Policy prediction reuse is excluded from latency.")
        report.notes.append(scope)
    if df.seed.nunique() == 1:
        report.notes.append("One ordering seed was used: no across-seed error bars or training-variance claims apply to this routing run.")
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.8), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ["psnr", "ssim", "latency_ms"],
                                 ["PSNR (dB; higher better)", "SSIM (higher better)", "Latency (ms; lower better)"]):
        stats = seed_summary(nontrivial, metric).reindex(methods)
        report.table(stats, f"routing_{metric}_nonstatic_noncut")
        for y, (_, row) in enumerate(stats.iterrows()):
            ax.errorbar(row["mean"], y, xerr=None if pd.isna(row["std"]) else row["std"],
                        fmt="o", color=colors[y], capsize=3)
        ax.set_xlabel(title); ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(len(methods)), [LABELS.get(m, m) for m in methods]); axes[0].invert_yaxis()
    fig.suptitle(f"Frozen-model comparison: quality and uncached latency\n{context}", fontsize=13)
    report.save(fig, "routing_quality_latency", scope + " Error bars are sample SD across content/sampling-seed means, not training uncertainty. Latency uses each pair's median timing repeat.")

    quality = seed_summary(nontrivial, "psnr").reindex(methods)["mean"]
    cost = seed_summary(nontrivial, "latency_ms").reindex(methods)["mean"]
    efficient = pareto_mask(quality, cost)
    fig, (ax, key) = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1, 1.2]}, layout="constrained")
    key.axis("off")
    for i, method in enumerate(methods):
        marker = "o" if efficient[i] else "X"
        ax.scatter(cost.iloc[i], quality.iloc[i], color=colors[i], marker=marker, s=65)
        y = 1 - (i + .6) / (len(methods) + 1)
        key.scatter(.02, y, color=colors[i], marker=marker, s=55, transform=key.transAxes)
        key.text(.07, y, f"{LABELS.get(method, method)}\n{quality.iloc[i]:.2f} dB; {cost.iloc[i]:.2f} ms",
                 fontsize=8.5, va="center", transform=key.transAxes)
    ax.set(xlabel="Latency per midpoint (ms)", ylabel="Mean PSNR (dB)", title="Quality / cost operating points")
    ax.grid(alpha=.2)
    key.text(0, 0, "Circle: nondominated   X: dominated\nPoint means; no significance claim.", fontsize=9, transform=key.transAxes)
    report.save(fig, "routing_pareto", scope + " The key lists every operating point without overlapping labels. Dominance is computed on point means.")

    conds = [c for c in CONDITIONS if c in set(df.condition)] + sorted(set(df.condition) - set(CONDITIONS))
    for metric, filename, title in [("psnr", "condition_psnr", "PSNR by condition (dB)"),
                                    ("latency_ms", "condition_latency", "Latency by condition (ms)"),
                                    ("neural_calls", "condition_neural_calls", "Mean neural calls per pair")]:
        matrix = df.pivot_table(index="method", columns="condition", values=metric, aggfunc="mean").reindex(index=methods, columns=conds)
        report.table(matrix, filename)
        fig, ax = plt.subplots(figsize=(max(8, len(conds) * .85), 6), layout="constrained")
        data = matrix.to_numpy()
        heat = ax.imshow(np.ma.masked_invalid(data), cmap="viridis", aspect="auto")
        for y, x in np.ndindex(data.shape):
            if np.isfinite(data[y, x]):
                norm = heat.norm(data[y, x])
                ax.text(x, y, f"{data[y, x]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if norm < .55 else "black")
        ax.set_xticks(range(len(conds)), conds, rotation=40, ha="right")
        ax.set_yticks(range(len(methods)), [LABELS.get(m, m) for m in methods]); ax.set_title(title)
        fig.colorbar(heat, ax=ax, shrink=.8)
        report.save(fig, filename, "All conditions included, averaged over content/sampling seeds. Perfect static matches can inflate PSNR; cut ground truth is a declared left-hold convention.")

    if "student_policy" in methods:
        matrix = nontrivial.pivot_table(index="method", columns="condition", values="psnr", aggfunc="mean")
        cols = [c for c in conds if c in matrix.columns]
        delta = matrix.reindex(index=methods, columns=cols).subtract(matrix.loc["student_policy", cols], axis=1)
        report.table(delta, "condition_psnr_gain_over_existing_policy")
        fig, ax = plt.subplots(figsize=(max(8, len(cols) * .85), 6), layout="constrained")
        values = delta.to_numpy(); limit = max(1e-6, float(np.nanmax(np.abs(values))))
        heat = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        for y, x in np.ndindex(values.shape):
            if np.isfinite(values[y, x]):
                ax.text(x, y, f"{values[y,x]:+.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(values[y,x]) > .55 * limit else "black")
        ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
        ax.set_yticks(range(len(methods)), [LABELS.get(m, m) for m in methods])
        ax.set_title("PSNR gain over existing policy (dB); static/cut excluded")
        fig.colorbar(heat, ax=ax, shrink=.8)
        report.save(fig, "condition_psnr_gain_over_existing_policy", "Paired per-condition PSNR differences relative to student_policy. Positive values favour the row method; zero identifies equal quality. Static/cut conventions are excluded.")

    for column, filename in [("route", "routing_routes"), ("decision", "routing_decisions")]:
        counts = pd.crosstab(df.method, df[column]).reindex(methods).fillna(0)
        fractions = counts.div(counts.sum(axis=1), axis=0)
        report.table(counts, filename + "_counts")
        ax = fractions.rename(index=LABELS).plot.barh(stacked=True, figsize=(10, 6), colormap="Set2")
        ax.invert_yaxis(); ax.set(xlabel="Fraction of midpoint pairs", ylabel="", xlim=(0, 1), title=f"Observed {column} distribution (all conditions)")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
        report.save(ax.figure, filename, "Observed frequencies on the supplied dataset. Routes concern midpoint generation, excluding QC-requested repair calls.")
    report.notes.append(f"Routing source: {directory.resolve()}; {context}; original timer scope: {meta.get('timer_scope')}. Synthetic content seeds and repeats are not training runs.")
    detailed_routing_figures(report, df, meta)
    if case_ids is not None:
        source_group_figures(report, df, meta, case_ids)


def repair_figures(report, directories):
    all_records, clips, seen = [], [], set()
    for directory in directories:
        comparison = report.read_json(directory / "comparison.json")
        identity = comparison.get("input_sha256", str(directory.resolve()))
        if identity in seen:
            raise ValueError("same repair input supplied more than once; this would double-count evidence")
        seen.add(identity)
        for policy, values in comparison["variants"].items():
            frame = report.read_csv(directory / f"{policy}_input_metrics.csv")
            for column in ("defective", "edited", "harmful_edit", "improved"):
                raw = frame[column].astype(str).str.lower()
                if not raw.isin(["true", "false", "1", "0"]).all():
                    raise ValueError(f"invalid Boolean values in {directory}: {column}")
                frame[column] = raw.isin(["true", "1"])
            frame["policy"], frame["fixture"] = policy, directory.name
            all_records.append(frame)
            clips.append({"policy": policy, "fixture": directory.name, "frames": comparison["frames"], **values})
    records = pd.concat(all_records, ignore_index=True)
    aggregate = aggregate_repairs(records)
    report.table(aggregate, "repair_pooled_counts")
    report.table(pd.DataFrame(clips), "repair_per_clip")
    report.table(records, "repair_per_input")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    names = aggregate.index.tolist()
    for ax, metric, numerator, denominator, title in [
        (axes[0], "clean_harmful_edit_rate", "harmful_clean_edits", "clean_frames", "Harmful clean edits (lower better)"),
        (axes[1], "defect_improvement_rate", "improved_defects", "defect_frames", "Improved injected defects (higher better)"),
        (axes[2], "edit_precision_for_known_defects", None, None, "Edits on known defects (precision)")]:
        for x, (_, row) in enumerate(aggregate.iterrows()):
            value = row[metric]
            if np.isfinite(value):
                ax.bar(x, value, color=plt.get_cmap("Set2")(x))
                label = f"{int(row[numerator])}/{int(row[denominator])}" if numerator else f"{value:.1%}"
                ax.text(x, value + .025, label, ha="center", fontsize=9)
            else:
                ax.text(x, .1, "undefined", ha="center", rotation=90, fontsize=8)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set(ylim=(0, 1.18), title=title, ylabel="Fraction")
    report.save(fig, "repair_preservation_tradeoff", "Previously saved synthetic repair fixtures, separate from natural midpoint evaluation. Frame counts are pooled across supplied clips, with explicit denominators. Undefined recall/precision is left undefined. Known-defect edit precision does not establish that an edit improves the defect.")
    clips = pd.DataFrame(clips)
    fixtures = list(dict.fromkeys(clips.fixture))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    for ax, metric, label in zip(axes, ["whole_output_mse", "review_rate_input_frames", "seconds"],
                                 ["Whole-output MSE (lower better)", "Input review fraction", "QC + repair + midpoints (seconds)"]):
        for i, policy in enumerate(names):
            values = clips[clips.policy == policy].set_index("fixture").reindex(fixtures)[metric]
            ax.plot(range(len(fixtures)), values, "o-", label=policy, color=plt.get_cmap("Set2")(i))
        ax.set_xticks(range(len(fixtures)), fixtures, rotation=25, ha="right")
        ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    report.save(fig, "repair_quality_review_runtime", "Each point is one supplied fixture, not a timing repetition. Reference videos are independently encoded. Runtime excludes loading, decoding, encoding and metrics. Larger review workload and changed quality must be considered alongside source preservation.")
    report.notes.append("Repair rates pool raw per-input records; repeated copies of the same input are rejected. Timings in repair_per_clip.csv include QC/repair/all midpoint generation, unlike routing-only timing.")


def training_figures(report, directory):
    rows, curves, budgets = [], [], set()
    for path in sorted(directory.glob("*/metrics.json")):
        match = re.fullmatch(r"(base|abl_loss_l1|abl_no_distill|abl_crop128|abl_no_aug)_s([012])", path.parent.name)
        if not match:
            continue
        metrics = report.read_json(path)
        if not metrics.get("finished"):
            continue
        import yaml
        cfg = yaml.safe_load(report.source(path.parent / "config.yaml"))
        budgets.add(cfg["train"]["iters"])
        name, seed = match[1], int(match[2])
        rows.append({"config": name, "seed": seed, **{k: metrics[k] for k in ("val_psnr", "val_ssim", "val_lpips")}})
        info = path.parent / "run_info.json"
        if info.exists():
            report.source(info)
        for key, value in metrics.items():
            if key.startswith("val128_psnr@"):
                curves.append({"config": name, "seed": seed, "step": int(key.split("@")[1]), "psnr": value})
    if not rows:
        raise ValueError("no completed baseline/ablation training records found")
    if len(budgets) != 1:
        raise ValueError("training ablations mix iteration budgets; compare equal-budget records")
    df = pd.DataFrame(rows); report.table(df, "training_seed_results")
    names = [n for n in TRAINING if n in set(df.config)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    for ax, metric in zip(axes, ["val_psnr", "val_ssim", "val_lpips"]):
        for x, name in enumerate(names):
            values = df[df.config == name][metric]
            ax.errorbar(x, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else None,
                        fmt="D", color="teal", capsize=4)
            ax.scatter(x + np.linspace(-.12, .12, len(values)), values, color="#18334d", s=20, zorder=4)
        ax.set_xticks(range(len(names)), [TRAIN_LABELS[n] for n in names], rotation=35, ha="right")
        ax.set_title(metric); ax.grid(axis="y", alpha=.2)
    report.save(fig, "training_ablations", f"Independent training seeds; fixed {next(iter(budgets))} iterations. Dots show runs; diamonds and bars show mean and sample SD. Higher PSNR/SSIM and lower LPIPS are preferred. Source provenance is explicit; these are not newly executed training runs.")
    if curves:
        cf = pd.DataFrame(curves); report.table(cf, "training_validation_progress")
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for i, name in enumerate(names):
            group = cf[cf.config == name]; color = plt.get_cmap("tab10")(i)
            for _, seed in group.groupby("seed"):
                ax.plot(seed.step, seed.psnr, color=color, alpha=.2)
            mean = group.groupby("step").psnr.mean()
            ax.plot(mean.index, mean.values, "o-", label=TRAIN_LABELS[name], color=color)
        ax.set(xlabel="Training iteration", ylabel="PSNR on fixed 128-example validation subset (dB)", title="Validation progress (not training loss)")
        ax.legend(); ax.grid(alpha=.2)
        report.save(fig, "training_validation_progress", "Thin lines are individual training seeds; thick lines are means at recorded checkpoints. Fixed-subset checkpoint scores differ from final full-validation scores. No unrecorded training-loss curve is invented.")
    report.notes.append(f"Training records explicitly supplied from {directory.resolve()}; counts per config: {df.groupby('config').size().to_dict()}. Inspect run_info.json to identify original hardware/dates. Missing seeds are not inferred.")


def baseline_figures(report, path, split, methods):
    data = report.read_json(path)
    available = {key.rsplit("__", 1)[0]: value for key, value in data.items() if key.endswith("__" + split)}
    rows = [{"method": method, **available[method]} for method in methods if method in available]
    if not rows:
        raise ValueError(f"no baseline records for split {split}")
    missing = [m for m in methods if m not in available]
    if missing:
        report.notes.append(f"Baseline records absent on {split}: {missing}. They were omitted, not inferred; run src.evaluate for the missing comparisons.")
    df = pd.DataFrame(rows).set_index("method"); report.table(df, "natural_baselines_" + split)
    labels = {**LABELS, "teacher": "RIFE teacher", "student_final_s0": "Final full student",
              "student_final_slim_w075_s0": "Final slim student (w0.75)"}
    fig, axes = plt.subplots(1, 3, figsize=(13, max(4, len(df) * .4)), sharey=True, layout="constrained")
    for ax, metric in zip(axes, ["psnr", "ssim", "lpips"]):
        ax.barh([labels.get(m, m) for m in df.index], df[metric], color="#087e8b")
        ax.set_title(f"{split}: {metric}"); ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Archived raw-model reference scores (original study)")
    report.save(fig, "natural_baselines", f"Saved raw-prediction comparisons on {split} only, using the shared metric implementation. LPIPS is lower-better. This is separate from frozen-policy emitted-output scoring. Full dataset evaluation seconds are not per-frame latency.")


def qc_figures(report, path):
    data = report.read_json(path)
    splits = [s for s in ["val", "test_id", "shift_snu"] if s in data]
    classes = ["clean", "frozen", "blur", "compression", "glitch"]
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4.8), squeeze=False, layout="constrained")
    for ax, split in zip(axes[0], splits):
        counts = np.asarray(data[split]["confusion"])
        fractions = np.divide(counts, counts.sum(1, keepdims=True), out=np.zeros_like(counts, dtype=float), where=counts.sum(1, keepdims=True) != 0)
        heat = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        for y, x in np.ndindex(counts.shape):
            ax.text(x, y, f"{counts[y,x]}\n{fractions[y,x]:.0%}", ha="center", va="center", fontsize=8, color="white" if fractions[y,x] > .55 else "black")
        ax.set_xticks(range(5), classes, rotation=40, ha="right"); ax.set_yticks(range(5), classes)
        ax.set(title=split, xlabel="Predicted class", ylabel="True class")
        report.table(pd.DataFrame(counts, index=classes, columns=classes), f"qc_confusion_{split}")
    fig.suptitle("Archived QC evaluation — separate from Vimeo midpoint test")
    report.save(fig, "qc_confusion", "Previously saved QC results: counts and row-normalized recall by true defect class. Shifted footage/corruptions are separate from ID and validation. These are not newly rerun QC tests.")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, metric, target in zip(axes, ["macro_f1", "high_cost_recall", "ece_after_T"], [.75, .9, .1]):
        ax.bar(splits, [data[s][metric] for s in splits], color="#087e8b")
        ax.axhline(target, ls="--", color="#c84b31", label=f"Target {target:.2f}")
        ax.set_title(metric); ax.legend(fontsize=8); ax.set_ylim(0, 1.05)
    report.save(fig, "qc_shift_calibration", "Saved QC metrics after temperature scaling. ECE is lower-better; macro-F1/recall are higher-better. The dashed targets are project requirements, not inferred confidence intervals. ECE summaries cannot reconstruct a reliability curve; use the original qc_calibration*.png outputs for reliability bins.")


def efficiency_figures(report, path):
    data = report.read_json(path)
    rows = []
    for name, value in data["models"].items():
        rows.append({"model": name, "params_M": value["params_M"], "gflops": value["gflops_448x256"],
                     "psnr": value["val_fp16"]["psnr"],
                     "gpu_720p_fp16_ms": value["latency"]["1280x720_fp16"]["median_ms"]})
    df = pd.DataFrame(rows); report.table(df, "efficiency_operating_points")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for i, row in df.iterrows():
        for ax, cost in zip(axes, ["params_M", "gpu_720p_fp16_ms"]):
            ax.scatter(row[cost], row.psnr, label=row.model, color=plt.get_cmap("tab10")(i), marker="o" if i < 6 else "s")
    axes[0].set_xlabel("Parameters (millions)"); axes[1].set_xlabel("GPU FP16 median latency at 720p (ms)")
    for ax in axes:
        ax.set_ylabel("Vimeo validation PSNR (FP16 autocast, dB)"); ax.grid(alpha=.2)
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.suptitle(f"Efficiency study on {data.get('gpu', 'hardware not recorded')}")
    report.save(fig, "model_efficiency", "Saved GPU efficiency study, separate from CPU routing. Quality uses validation FP16 autocast; latency uses pure FP16 at 720p. Read the original study for that precision distinction. Single model variants have no invented seed error bars.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routing", type=Path, required=True)
    ap.add_argument("--case-ids", type=Path, help="matching natural-cache ids.json for source-group bootstrap diagnostics")
    ap.add_argument("--repairs", type=Path, nargs="+", default=[])
    ap.add_argument("--training-runs", type=Path)
    ap.add_argument("--baseline-summary", type=Path)
    ap.add_argument("--baseline-split", default="vimeo_val")
    ap.add_argument("--baseline-methods", nargs="+", default=BASELINES, help="saved evaluator method tags to plot")
    ap.add_argument("--qc", type=Path)
    ap.add_argument("--efficiency", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("output directory exists; choose a new report name")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})
    args.output.mkdir(parents=True)
    report = Report(args.output)
    report.source(Path(__file__))
    try:
        routing_figures(report, args.routing, args.case_ids)
        if args.repairs:
            repair_figures(report, args.repairs)
        if args.training_runs:
            training_figures(report, args.training_runs)
        if args.baseline_summary:
            baseline_figures(report, args.baseline_summary, args.baseline_split, args.baseline_methods)
        if args.qc:
            qc_figures(report, args.qc)
        if args.efficiency:
            efficiency_figures(report, args.efficiency)
    except (OSError, KeyError, ValueError) as error:
        ap.exit(2, f"Incomplete report in {args.output}: {error}\n")
    report.finish()
    print(f"Exported {len(report.figures)} PNG/PDF figure pairs and CSV tables to {args.output.resolve()}")


if __name__ == "__main__":
    main()
