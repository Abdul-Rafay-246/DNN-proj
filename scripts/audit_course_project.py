"""Check saved course evidence without training or reading any locked dataset.

    python scripts/audit_course_project.py

The audit verifies file consistency, not the scientific authenticity of imported results.
"""
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def frozen_validation_evidence():
    """Inspect saved evidence only; never open validation or test arrays."""
    policy_path = ROOT / "configs/adaptive_cpu_validated.json"
    if not policy_path.exists():
        return {"complete": False}
    policy = json.loads(policy_path.read_text())
    directory = ROOT / policy["validation_run"]
    manifest = directory / "manifest.json"
    if not manifest.exists() or not (directory / "per_pair.csv").exists():
        return {"complete": False, "reason": "saved validation evidence missing"}
    meta = json.loads(manifest.read_text())
    matches = (hashlib.sha256(manifest.read_bytes()).hexdigest() == policy.get("validation_manifest_sha256") and
               hashlib.sha256((directory / "per_pair.csv").read_bytes()).hexdigest() == policy.get("validation_results_sha256"))
    return {"complete": bool(policy.get("frozen") and matches and meta.get("status") == "complete" and
                              meta["arguments"]["split"] == "vimeo_val"),
            "directory": str(directory), "cases": meta.get("cases"),
            "decision": policy.get("validation_decision"), "scope": policy.get("scope")}


def frozen_test_evidence():
    """Check the completed follow-up and figure inventory without model inference."""
    directory = ROOT / "results/course_cpu/vimeo_test_frozen"
    path = directory / "manifest.json"
    if not path.exists():
        return {"complete": False}
    meta = json.loads(path.read_text())
    policy = ROOT / "configs/adaptive_cpu_validated.json"
    complete = bool(meta.get("status") == "complete" and meta.get("phase") == "final" and
                    meta["arguments"]["split"] == "vimeo_test" and meta["arguments"].get("final") and
                    policy.exists() and hashlib.sha256(policy.read_bytes()).hexdigest() == meta.get("policy_sha256"))
    figures = ROOT / "results/report_figures/vimeo_test_complete/figure_manifest.json"
    inventory = json.loads(figures.read_text())["figures"] if figures.exists() else []
    return {"complete": complete, "directory": str(directory), "cases": meta.get("cases"),
            "measurements": meta.get("measurements"), "figure_pairs": len(inventory),
            "figure_files_present": bool(inventory) and all((figures.parent / (item["name"] + "." + ext)).exists()
                                                            for item in inventory for ext in ("png", "pdf")),
            "scope": "frozen official Vimeo midpoint-test follow-up; archived QC/repair evidence is separate"}


def validation_evidence(name, seed, metrics):
    """Resolve seed-0 schedule-run aliases without rewriting historical files."""
    canonical = ROOT / "results/eval" / f"student_{name}_s{seed}__vimeo_val.csv"
    candidates = [canonical]
    if seed == 0:
        original = "student_base" if name == "base" else name
        candidates.append(ROOT / "results/eval" / f"student_sched1500_{original}_s0__vimeo_val.csv")
    mismatches = []
    for path in candidates:
        if not path.exists():
            continue
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
        if not rows:
            continue
        means = {key: statistics.mean(float(row[key]) for row in rows) for key in ("psnr", "ssim", "lpips")}
        matches = all(abs(means[key] - metrics[f"val_{key}"]) < 1e-7 for key in means)
        if matches:
            return {"validation_csv": str(path.relative_to(ROOT)), "validation_rows": len(rows),
                    "validation_matches_metrics": True, "validation_means": means,
                    "mismatching_canonical_candidates": mismatches}
        mismatches.append({"path": str(path.relative_to(ROOT)), "means": means})
    return {"validation_csv": None, "validation_matches_metrics": False,
            "mismatching_canonical_candidates": mismatches}


def main():
    names = ("base", "abl_loss_l1", "abl_no_distill", "abl_crop128", "abl_no_aug")
    ablations = {}
    for name in names:
        runs = []
        for seed in (0, 1, 2):
            path = ROOT / "results/runs" / f"{name}_s{seed}"
            metrics = path / "metrics.json"
            info = path / "run_info.json"
            if metrics.exists():
                data = json.loads(metrics.read_text())
                provenance = json.loads(info.read_text()) if info.exists() else {}
                if data.get("finished"):
                    runs.append({"seed": seed, "val_psnr": data["val_psnr"],
                                 "metrics": str(metrics.relative_to(ROOT)), "original_git": provenance.get("git"),
                                 "original_device": provenance.get("gpu"), "config_present": (path / "config.yaml").exists(),
                                 "train_minutes": data.get("train_minutes"),
                                 **validation_evidence(name, seed, data)})
        scores = [row["val_psnr"] for row in runs]
        ablations[name] = {"n_training_seeds": len(runs), "val_psnr_mean": statistics.mean(scores) if scores else None,
                           "val_psnr_sample_std": statistics.stdev(scores) if len(scores) > 1 else None, "runs": runs}
    checks = {
        "four_ablations_with_three_training_seeds": all(len(ablations[n]["runs"]) == 3 for n in names),
        "saved_training_configs": all(r["config_present"] for a in ablations.values() for r in a["runs"]),
        "ablation_csvs_match_saved_metrics": all(r["validation_matches_metrics"] for a in ablations.values() for r in a["runs"])
                                             and all(len(a["runs"]) == 3 for a in ablations.values()),
        "baseline_comparison": (ROOT / "results/eval/summary.json").exists(),
        "efficiency_pareto": (ROOT / "results/figures/pareto.png").exists(),
        "qc_gradcam": (ROOT / "results/figures/qc_gradcam.png").exists(),
        "calibration_and_reliability": (ROOT / "results/qc/qc_results_final.json").exists() and (ROOT / "results/figures/qc_calibration_final.png").exists(),
        "five_validation_failure_cases": len(list((ROOT / "results/failure_cases/vimeo_val").glob("fail_*.png"))) >= 5,
        "failure_diagnoses": (ROOT / "results/failure_cases/README.md").exists(),
        "requirements_and_protocol": (ROOT / "docs/COURSE_PROJECT.md").exists(),
        "model_card": (ROOT / "docs/MODEL_CARD.md").exists(),
        "report_visualization_script": (ROOT / "scripts/visualize_new_run.py").exists(),
    }
    core_names = [f"{name}_s{s}" for name in names for s in (0, 1, 2)]
    core_names += [f"{name}_s0" for name in ("final", "final_w075", "final_w05", "final_slim_w10", "final_slim_w075", "final_slim_w05")]
    core_names += [f"{name}_s{s}" for name in ("qc_ce", "qc_focal") for s in (0, 1, 2)]
    core_times = []
    for name in core_names:
        path = ROOT / "results/runs" / name / "metrics.json"
        if path.exists():
            data = json.loads(path.read_text())
            if data.get("finished") and data.get("train_minutes") is not None:
                core_times.append({"run": name, "train_minutes": data["train_minutes"]})
    validation = frozen_validation_evidence()
    final_test = frozen_test_evidence()
    results = {"scope": "audit of supplied historical evidence, not a local rerun or authenticity verification", "checks": checks,
               "new_natural_validation": validation,
               "new_frozen_test": final_test,
               "training_ablations": ablations,
               "recorded_training_time": {"completed_core_runs": len(core_times),
                                          "total_recorded_minutes": sum(r["train_minutes"] for r in core_times),
                                          "scope": "sum of saved per-run timers, excluding download/setup and unrecorded workflow costs",
                                          "runs": core_times},
               "local_data": {split: (ROOT / "data/processed" / split / "triplets.npy").exists()
                              for split in ("vimeo_train", "vimeo_val", "vimeo_test")},
               "historical_final_marker": "results/final/DONE.json",
               "remaining_submission_work": ([] if validation["complete"] else ["natural-video validation of the new policy"]) +
                                             ([] if final_test["complete"] else ["frozen-policy follow-up test comparison; original benchmark results are already known"]) +
                                             ["team-reviewed IEEE report PDF (maximum 12 pages)", "individual contributions and viva preparation"]}
    output = ROOT / "results/course_audit.json"
    output.write_text(json.dumps(results, indent=2) + "\n")
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'MISSING'} {name}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
