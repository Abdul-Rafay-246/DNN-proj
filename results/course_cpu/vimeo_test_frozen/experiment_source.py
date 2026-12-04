"""Reproducible CPU comparison of frozen models and an experimental routing policy.

    python -m src.course_experiment --output results/course_cpu/first
    python -m src.course_experiment --split vimeo_val --n 30 --output results/course_cpu/natural_val

Synthetic seeds change input content. They are NOT independent training runs.
Runtime repeats measure timing variation, NOT model/quality uncertainty.
Validation is the default natural-data mode. Vimeo test requires explicit --final
and a frozen validation policy. Historical results are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch

from .adaptive import AdaptiveInterpolator, RoutingConfig, emitted_frame
from .baselines import farneback_midpoint
from .metrics import psnr, ssim
from .pipeline import DEFAULT_VFI, System
from .utils import ROOT, count_params, git_hash

METHODS = ("duplicate", "average", "farneback", "student", "slim", "student_policy", "adaptive",
           "no_static", "global_only", "no_cut", "no_uncertainty")
CONDITIONS = ("static", "slow", "translation", "small_object", "rotation", "occlusion", "cut",
              "noise", "blur", "low_light", "jpeg")


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


class PairPredictionCache:
    """Reuse a frozen model prediction across policies during quality scoring only."""
    def __init__(self, interpolate):
        self._interpolate = interpolate
        self._pair = None
        self._result = None

    def interpolate(self, left, right):
        if self._pair is None or self._pair[0] is not left or self._pair[1] is not right:
            self._result = self._interpolate(left, right)
            self._pair = (left, right)
        return self._result


def final_policy_error(split, final, policy, student_sha256, uncertainty_sha256=None,
                       slim_sha256=None, implementation_sha256=None):
    """Check final-mode authorization before any test dataset is opened."""
    if split != "vimeo_test":
        return None
    if not final:
        return "vimeo_test requires --final; use vimeo_val for development"
    if not policy.get("frozen") or policy.get("validation_split") != "vimeo_val":
        return "test evaluation requires a frozen validation policy via --policy"
    fingerprint = hashlib.sha256(json.dumps(policy.get("policy"), sort_keys=True).encode()).hexdigest()
    if policy.get("routing_sha256") != fingerprint:
        return "routing settings differ from the frozen validation operating point"
    if policy.get("student_sha256") != student_sha256:
        return "student checkpoint differs from the frozen validation policy"
    if not policy.get("uncertainty_sha256") or policy["uncertainty_sha256"] != uncertainty_sha256:
        return "uncertainty calibration differs from the frozen validation policy"
    if slim_sha256 is not None and policy.get("slim_sha256") != slim_sha256:
        return "slim checkpoint differs from the frozen validation policy"
    for name, expected in policy.get("implementation_sha256", {}).items():
        if (implementation_sha256 or {}).get(name) != expected:
            return f"implementation differs from the frozen validation policy: {name}"
    return None


def freeze_validation_policy(directory, destination, max_psnr_loss=.2):
    """Freeze a predeclared routing candidate after a complete validation-only run.

    This checks the quality budget; it does not optimize thresholds or certify a
    speed improvement. Negative cost findings remain part of the saved decision.
    """
    directory, destination = Path(directory), Path(destination)
    if destination.exists():
        raise ValueError("frozen policy already exists; never overwrite a final operating point")
    if not np.isfinite(max_psnr_loss) or max_psnr_loss < 0:
        raise ValueError("max_psnr_loss must be finite and nonnegative")
    meta = json.loads((directory / "manifest.json").read_text())
    if meta.get("status") != "complete" or meta["arguments"]["split"] != "vimeo_val":
        raise ValueError("freezing requires a completed vimeo_val run")
    frame = pd.read_csv(directory / "per_pair.csv")
    if frame.duplicated(["case", "method"]).any() or frame.case.nunique() != meta["cases"]:
        raise ValueError("validation case records are inconsistent")
    methods = set(meta["arguments"]["methods"])
    if not {"adaptive", "student_policy"}.issubset(methods) or any(
            set(group.method) != methods for _, group in frame.groupby("case")):
        raise ValueError("freezing requires matched adaptive and existing-policy cases")
    means = frame.groupby("method")[["psnr", "ssim", "latency_ms", "neural_calls"]].mean()
    adaptive, original = means.loc["adaptive"], means.loc["student_policy"]
    delta = float(adaptive.psnr - original.psnr)
    if not np.isfinite(delta) or delta < -max_psnr_loss:
        raise ValueError("adaptive quality exceeds the declared PSNR loss budget; do not freeze it")
    calibration_hash = meta.get("uncertainty_sha256")
    if calibration_hash is None and (directory / "validation_inputs.json").exists():
        calibration_hash = json.loads((directory / "validation_inputs.json").read_text()).get("uncertainty_sha256")
    if calibration_hash is None or digest(ROOT / "results/uncertainty_tau.json") != calibration_hash:
        raise ValueError("validation uncertainty calibration is missing or changed")
    for argument, key in (("vfi", "student_sha256"), ("slim", "slim_sha256")):
        if meta.get(key) and digest(meta["arguments"][argument]) != meta[key]:
            raise ValueError(f"validation checkpoint changed: {argument}")
    for name, expected in meta["implementation_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"validation implementation changed: {name}")
    speedup = float(original.latency_ms / adaptive.latency_ms) if np.isfinite(adaptive.latency_ms) and adaptive.latency_ms > 0 else None
    decision = {"rule": "retain predeclared candidate if mean PSNR loss versus existing policy is <= budget; no threshold search",
                "max_psnr_loss_db": max_psnr_loss, "psnr_delta_db": delta,
                "quality_budget_passed": True, "neural_call_reduction_fraction": float(1 - adaptive.neural_calls / original.neural_calls),
                "measured_speedup_vs_existing_policy": speedup,
                "adaptive_routes": meta["routes"]["adaptive"],
                "quality_pairs": meta["cases"], "timing_pairs": meta.get("timing_subset_cases", meta["cases"]),
                "warning": "Passing the quality budget does not establish CPU savings, repair safety or superiority to raw interpolation."}
    frozen = {"status": "frozen validation comparison candidate; inspect validation_decision for cost findings",
              "frozen": True, "frozen_at": datetime.now(ZoneInfo("Asia/Karachi")).isoformat(),
              "validation_split": "vimeo_val", "validation_run": str(directory),
              "validation_manifest_sha256": digest(directory / "manifest.json"),
              "validation_results_sha256": digest(directory / "per_pair.csv"),
              "validation_dataset_sha256": meta.get("dataset_sha256"),
              "student_sha256": meta["student_sha256"], "slim_sha256": meta.get("slim_sha256"),
              "uncertainty_sha256": calibration_hash, "implementation_sha256": meta["implementation_sha256"],
              "scope": "midpoint routing only; QC-driven repair guards remain experimental",
              "routing_sha256": hashlib.sha256(json.dumps(meta["policy"], sort_keys=True).encode()).hexdigest(),
              "validation_decision": decision, "policy": meta["policy"]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as out:
        out.write(json.dumps(frozen, indent=2) + "\n")
    (directory / "validation_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    neural_method = "student_policy" if meta["policy"]["uncertainty_guard"] else "student"
    if {"average", "duplicate", neural_method}.issubset(methods):
        # Diagnostic only: branch outputs are existing, measured predictions. No
        # alternative latency is inferred, and this does not change the candidate.
        signals = frame[frame.method == "adaptive"].set_index("case")
        scores = frame.pivot(index="case", columns="method", values=["psnr", "ssim"]).reindex(signals.index)
        policy = meta["policy"]
        cuts = ((signals.global_change >= policy["cut_change_threshold"]) &
                (signals.hist_distance >= policy["cut_hist_threshold"]) & policy["cut_guard"])
        change = signals["max_tile_change" if policy["spatial_guard"] else "global_change"]
        sensitivity = []
        for threshold in sorted({policy["static_threshold"], .01, .02, .03, .04, .05, .06, .075, .1, .15}):
            static = (change <= threshold) & ~cuts & policy["static_shortcut"]
            differences = {}
            for metric in ("psnr", "ssim"):
                predicted = np.where(cuts, scores[(metric, "duplicate")],
                                     np.where(static, scores[(metric, "average")], scores[(metric, neural_method)]))
                differences[metric] = predicted - scores[(metric, "student_policy")].to_numpy()
            sensitivity.append({"static_threshold": threshold, "shortcut_pairs": int((cuts | static).sum()),
                                "neural_call_reduction_fraction": float((cuts | static).mean()),
                                "mean_psnr_delta_db": float(differences["psnr"].mean()),
                                "mean_ssim_delta": float(differences["ssim"].mean()),
                                "worst_pair_psnr_delta_db": float(differences["psnr"].min()),
                                "pairs_losing_over_2db": int((differences["psnr"] < -2).sum())})
        pd.DataFrame(sensitivity).to_csv(directory / "static_threshold_sensitivity.csv", index=False)
    return frozen


def synthetic_cases(seed, width, height):
    """Analytic ground truth at t=0; endpoints at t=-1,+1. Cut GT uses left hold."""
    rng = np.random.default_rng(seed)
    texture = rng.integers(25, 210, (height, width, 3), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), .8)
    yy, xx = np.mgrid[:height, :width]
    texture[(((xx // 12) + (yy // 12)) % 2) == 0] //= 2
    speed = float(rng.uniform(3, 6))

    def shifted(dx):
        return cv2.warpAffine(texture, np.float32([[1, 0, dx], [0, 1, 0]]), (width, height),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

    clean = (shifted(-speed), texture.copy(), shifted(speed))
    for condition in CONDITIONS:
        left, gt, right = (f.copy() for f in clean)
        if condition == "static":
            left = right = gt = texture.copy()
        elif condition == "slow":
            left, gt, right = shifted(-.12), texture.copy(), shifted(.12)
        elif condition in ("small_object", "occlusion"):
            def object_frame(t):
                image = Image.fromarray(np.full_like(texture, (31, 48, 63)))
                draw = ImageDraw.Draw(image)
                x = round(width * .5 + t * speed)
                y = height // 2
                r = 2 if condition == "small_object" else max(5, height // 7)
                draw.rectangle((x - r, y - r, x + r, y + r), fill=(215, 170, 70))
                if condition == "occlusion":
                    draw.rectangle((width // 2, 0, width // 2 + max(2, width // 30), height), fill=(75, 105, 100))
                return np.asarray(image).copy()
            left, gt, right = (object_frame(t) for t in (-1, 0, 1))
        elif condition == "rotation":
            def rotated(angle):
                matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
                return cv2.warpAffine(texture, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
            angle = float(rng.uniform(3, 8))
            left, gt, right = rotated(-angle), texture.copy(), rotated(angle)
        elif condition == "cut":
            left = np.full_like(texture, (25, 50, 115))
            right = np.full_like(texture, (230, 145, 35))
            gt = left.copy()  # Explicit timing convention; exclude cuts from motion-quality headline.
        elif condition == "noise":
            left, right = (np.clip(f.astype(float) + rng.normal(0, 12, f.shape), 0, 255).astype(np.uint8)
                           for f in (left, right))
        elif condition == "blur":
            left, right = (cv2.GaussianBlur(f, (9, 9), 2) for f in (left, right))
        elif condition == "low_light":
            left, right = ((f.astype(float) * .35).round().astype(np.uint8) for f in (left, right))
        elif condition == "jpeg":
            def compress(frame):
                encoded = cv2.imencode(".jpg", frame[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 20])[1]
                return cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1].copy()
            left, right = compress(left), compress(right)
        yield {"id": f"synthetic_s{seed}_{condition}", "seed": seed, "condition": condition,
               "f0": left, "gt": gt, "f1": right}


def validation_cases(split, seeds, n, all_examples=False):
    from .datasets import open_split
    ds = open_split(split)
    for seed in seeds:
        for index in np.random.default_rng(seed).permutation(len(ds))[:len(ds) if all_examples else n]:
            item = ds[int(index)]
            arrays = {k: item[k].permute(1, 2, 0).mul(255).round().byte().numpy() for k in ("i0", "gt", "i1")}
            yield {"id": f"{split}_s{seed}_idx{index}", "seed": seed,
                   "condition": "natural_test" if split == "vimeo_test" else "natural_val",
                   "f0": arrays["i0"], "gt": arrays["gt"], "f1": arrays["i1"]}


def simple_result(frame, route):
    return {"frame": frame, "decision": "insert", "u": None, "route": route, "neural_calls": 0}


def make_methods(system, slim, config):
    def raw(model, label):
        def predict(a, b):
            result = model.interpolate(a, b)
            return {**result, "decision": "insert", "route": label, "neural_calls": 1}
        return predict

    methods = {
        "duplicate": lambda a, b: simple_result(a.copy(), "duplicate"),
        "average": lambda a, b: simple_result(((a.astype(np.float32) + b.astype(np.float32)) / 2).round().astype(np.uint8), "average"),
        "farneback": lambda a, b: simple_result(farneback_midpoint(a, b), "farneback"),
        "student": raw(system, "student_raw"),
        "slim": raw(slim, "slim_raw") if slim else None,
        "student_policy": lambda a, b: {**system.interpolate(a, b), "route": "student", "neural_calls": 1},
    }
    variants = {"adaptive": config, "no_static": replace(config, static_shortcut=False),
                "global_only": replace(config, spatial_guard=False), "no_cut": replace(config, cut_guard=False),
                "no_uncertainty": replace(config, uncertainty_guard=False)}
    methods.update({name: AdaptiveInterpolator(system.interpolate, c).interpolate for name, c in variants.items()})
    return methods


def image_metrics(pred, gt, f0, f1):
    a, b = (torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float() / 255 for x in (pred, gt))
    error = (pred.astype(float) - gt.astype(float)) / 255
    changed = np.abs(f0.astype(float) - f1.astype(float)).mean(2) > 2
    region = float(-10 * np.log10(max(1e-10, np.mean(error[changed] ** 2)))) if changed.any() else None
    return {"psnr": float(psnr(a, b)[0]), "ssim": float(ssim(a, b)[0]),
            "mae": float(np.abs(error).mean()), "changed_region_psnr": region}


def plots_and_failures(output, df, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Plot raw reconstruction quality separately from rejection-policy quality.
    headline = df[~df.condition.isin(["static", "cut"])]
    grouped = headline.groupby("method")[["psnr", "latency_ms"]].mean()
    dominated = {}
    for name, row in grouped.iterrows():
        dominated[name] = any(other.latency_ms <= row.latency_ms and other.psnr >= row.psnr and
                              (other.latency_ms < row.latency_ms or other.psnr > row.psnr)
                              for key, other in grouped.iterrows() if key != name)
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, row in grouped.iterrows():
        ax.scatter(row.latency_ms, row.psnr, marker="x" if dominated[name] else "o")
        ax.annotate(name, (row.latency_ms, row.psnr), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("End-to-end midpoint latency (ms); model load / metrics excluded")
    ax.set_ylabel("Mean PSNR (dB), excluding static and cut fixtures")
    ax.set_title("Measured quality/cost trade-off; x = dominated in this run")
    fig.tight_layout(); fig.savefig(output / "pareto.png", dpi=130); plt.close(fig)
    failure_dir = output / "failures"
    failure_dir.mkdir()
    failures = []
    for rank, (score, case, result, pred) in enumerate(sorted(examples, key=lambda x: x[0])[:5], 1):
        error = np.abs(pred.astype(float) - case["gt"].astype(float)).mean(2) / 255
        fig, axes = plt.subplots(1, 5, figsize=(15, 3))
        for ax, image, title in zip(axes, [case["f0"], case["gt"], case["f1"], pred, error],
                                    ["left", "true middle", "right", "emitted output", "absolute error"]):
            ax.imshow(image, **({"cmap": "magma", "vmin": 0, "vmax": .3} if image.ndim == 2 else {}))
            ax.set_title(title); ax.axis("off")
        fig.suptitle(f"{case['id']}: {score:.2f} dB, route {result['route']}, decision {result['decision']}")
        fig.tight_layout(); filename = f"failure_{rank:02d}.png"
        fig.savefig(failure_dir / filename, dpi=110); plt.close(fig)
        failures.append({"case": case["id"], "psnr": score, "route": result["route"], "decision": result["decision"],
                         "panel": "failures/" + filename, "diagnosis": "Inspect the error panel and condition; cause/fix requires human review."})
    return dominated, failures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["synthetic", "vimeo_val", "davis_val", "vimeo_test"], default="synthetic")
    ap.add_argument("--final", action="store_true", help="explicit access to vimeo_test after validation settings are frozen")
    ap.add_argument("--no-git", action="store_true", help="do not invoke Git, including provenance queries")
    ap.add_argument("--all", dest="all_examples", action="store_true", help="score every natural example once; requires one ordering seed")
    ap.add_argument("--fast-quality", action="store_true", help="share model predictions between policies for quality; time an uncached subset separately")
    ap.add_argument("--timing-n", type=int, default=100, help="cases with uncached timing in --fast-quality mode")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=30, help="Validation examples per data seed; not used for synthetic fixtures.")
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3, help="Timing repeats per pair/method, not training seeds.")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--policy", type=Path, default=ROOT / "configs/adaptive_cpu.json")
    ap.add_argument("--vfi", type=Path, default=DEFAULT_VFI)
    ap.add_argument("--slim", type=Path, default=ROOT / "checkpoints/final_slim_w075_s0/best.pt")
    ap.add_argument("--output", type=Path, required=True, help="New directory; previous experiments are never overwritten.")
    args = ap.parse_args()
    if min(args.width, args.height) < 32 or min(args.n, args.threads, args.repeats, args.timing_n) < 1 or args.warmup < 0:
        ap.error("dimensions must be >=32; n/threads/repeats positive; warmup nonnegative")
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("data seeds must be unique")
    if len(set(args.methods)) != len(args.methods):
        ap.error("methods must be unique")
    if args.all_examples and (args.split == "synthetic" or len(args.seeds) != 1):
        ap.error("--all requires a natural split and exactly one ordering seed")
    policy_document = json.loads(args.policy.read_text())
    implementation_hashes = {name: digest(ROOT / name) for name in
                             ("src/adaptive.py", "src/baselines.py", "src/pipeline.py", "src/models/student.py", "src/models/teacher.py")}
    error = final_policy_error(args.split, args.final, policy_document, digest(args.vfi),
                               digest(ROOT / "results/uncertainty_tau.json"),
                               digest(args.slim) if "slim" in args.methods else None, implementation_hashes)
    if error:
        ap.error(error)
    if args.output.exists():
        ap.error("output directory already exists; use a new experiment name")
    if args.split != "synthetic" and not (ROOT / "data/processed" / ("val" if args.split == "davis_val" else args.split) / "triplets.npy").exists():
        ap.error("validation dataset is not installed; prepare it first or use --split synthetic for a smoke test")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    config = RoutingConfig.load(args.policy)
    system = System(args.vfi, device="cpu")
    slim = System(args.slim, device="cpu") if "slim" in args.methods else None
    methods = make_methods(system, slim, config)
    quality_methods = make_methods(PairPredictionCache(system.interpolate),
                                   PairPredictionCache(slim.interpolate) if slim else None, config) if args.fast_quality else methods
    args.output.mkdir(parents=True)
    metadata = {"started": datetime.now(ZoneInfo("Asia/Karachi")).isoformat(),
                "git": "not queried (--no-git)" if args.no_git else git_hash(),
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "policy": config.to_dict(), "policy_sha256": digest(args.policy),
                "student_sha256": digest(args.vfi), "slim_sha256": digest(args.slim) if slim else None,
                "experiment_code_sha256": digest(__file__),
                "implementation_sha256": implementation_hashes,
                "uncertainty_sha256": digest(ROOT / "results/uncertainty_tau.json"),
                "uncertainty_thresholds": system.taus,
                "python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
                "platform": platform.platform(), "processor": platform.processor(), "device": "cpu", "threads": args.threads,
                "seed_semantics": "independent synthetic content or validation sampling, not training",
                "timer_scope": "RGB uint8 inputs -> emitted RGB uint8 midpoint; routing, transfers and model included; loading/I-O/metrics excluded",
                "quality_scope": "all examples including rejected-frame duplicate fallbacks; raw student/slim reported separately",
                "params_student": count_params(system.vfi), "params_slim": count_params(slim.vfi) if slim else None,
                "synthetic_only": args.split == "synthetic", "status": "running"}
    if args.split != "synthetic":
        cache = ROOT / "data/processed" / ("val" if args.split == "davis_val" else args.split)
        metadata["dataset_sha256"] = {name: digest(cache / name) for name in ("frames.npy", "triplets.npy", "ids.json", "seqs.json") if (cache / name).exists()}
    metadata.update(phase="final" if args.split == "vimeo_test" else ("synthetic_development" if args.split == "synthetic" else "validation"),
                    fast_quality=args.fast_quality,
                    quality_execution="one prediction per frozen model/pair, shared between policies" if args.fast_quality else "independent method execution",
                    timing_execution="uncached independent methods; fixed seed-123 subset" if args.fast_quality else "all cases, independent methods")
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "experiment_source.py").write_bytes(Path(__file__).read_bytes())
    (args.output / "uncertainty_tau_snapshot.json").write_bytes((ROOT / "results/uncertainty_tau.json").read_bytes())
    cases = list(case for seed in args.seeds for case in synthetic_cases(seed, args.width, args.height)) if args.split == "synthetic" else list(validation_cases(args.split, args.seeds, args.n, args.all_examples))
    rows, examples = [], []
    warmed = set()
    quality_started = time.perf_counter()
    for index, case in enumerate(cases):
        metric_cache = {}
        order = list(args.methods)
        random.Random(f"{case['seed']}:{case['id']}").shuffle(order)
        for name in order:
            fn = quality_methods[name]
            resolution = (name, case["f0"].shape)
            if not args.fast_quality and resolution not in warmed:
                for _ in range(args.warmup):
                    fn(case["f0"], case["f1"])
                warmed.add(resolution)
            timings = []
            for _ in range(1 if args.fast_quality else args.repeats):
                started = time.perf_counter()
                result = fn(case["f0"], case["f1"])
                pred = emitted_frame(result, case["f0"])
                timings.append((time.perf_counter() - started) * 1000)
            prediction_hash = hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest()
            if prediction_hash not in metric_cache:
                metric_cache[prediction_hash] = image_metrics(pred, case["gt"], case["f0"], case["f1"])
            row = {"case": case["id"], "seed": case["seed"], "condition": case["condition"], "method": name,
                   **metric_cache[prediction_hash], "prediction_sha256": prediction_hash,
                   "latency_ms": None if args.fast_quality else float(np.median(timings)),
                   "timing_std_ms": float(np.std(timings, ddof=1)) if len(timings) > 1 else None,
                   "timing_repeats_ms": None if args.fast_quality else json.dumps(timings), "decision": result["decision"], "route": result["route"],
                   "neural_calls": result["neural_calls"], "u": result.get("u"),
                   **{k: result[k] for k in ("global_change", "max_tile_change", "hist_distance") if k in result}}
            rows.append(row)
            if name == "adaptive":
                examples.append((row["psnr"], case, result, pred.copy()))
                examples = sorted(examples, key=lambda item: item[0])[:5]
        if not args.fast_quality or (index + 1) % 10 == 0 or index == 0 or index + 1 == len(cases):
            elapsed = time.perf_counter() - quality_started
            print(f"[quality {index + 1}/{len(cases)}] elapsed {elapsed:.1f}s; ETA {elapsed / (index + 1) * (len(cases) - index - 1):.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(args.output / "per_pair.csv", index=False)
    metadata["quality_seconds"] = time.perf_counter() - quality_started
    if args.fast_quality:
        lookup = {(row["case"], row["method"]): row for row in rows}
        sample = np.random.default_rng(123).permutation(len(cases))[:args.timing_n]
        timings_out = []
        timing_started = time.perf_counter()
        for position, case_index in enumerate(sample):
            case = cases[int(case_index)]
            order = list(args.methods)
            random.Random(f"timing:{case['id']}").shuffle(order)
            for name in order:
                fn = methods[name]
                resolution = (name, case["f0"].shape)
                if resolution not in warmed:
                    for _ in range(args.warmup):
                        fn(case["f0"], case["f1"])
                    warmed.add(resolution)
                measured = []
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    result = fn(case["f0"], case["f1"])
                    pred = emitted_frame(result, case["f0"])
                    measured.append((time.perf_counter() - started) * 1000)
                row = lookup[(case["id"], name)]
                if hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest() != row["prediction_sha256"]:
                    raise RuntimeError(f"cached quality and uncached timing outputs differ: {case['id']}, {name}")
                timing = {"case": case["id"], "method": name, "latency_ms": float(np.median(measured)),
                          "timing_std_ms": float(np.std(measured, ddof=1)) if len(measured) > 1 else None,
                          "timing_repeats_ms": json.dumps(measured)}
                row.update({k: v for k, v in timing.items() if k not in ("case", "method")})
                timings_out.append(timing)
            if (position + 1) % 10 == 0 or position == 0 or position + 1 == len(sample):
                elapsed = time.perf_counter() - timing_started
                print(f"[uncached timing {position + 1}/{len(sample)}] elapsed {elapsed:.1f}s; ETA {elapsed / (position + 1) * (len(sample) - position - 1):.1f}s", flush=True)
                pd.DataFrame(timings_out).to_csv(args.output / "timings.csv", index=False)
        metadata.update(timing_seconds=time.perf_counter() - timing_started,
                        timing_subset_cases=len(sample), timing_sample_seed=123)
    df = pd.DataFrame(rows)
    df.to_csv(args.output / "per_pair.csv", index=False)
    seed_means = df.groupby(["method", "seed"])[["psnr", "ssim", "mae", "latency_ms", "neural_calls"]].mean().reset_index()
    seed_means.to_csv(args.output / "per_seed.csv", index=False)
    summary = seed_means.groupby("method")[["psnr", "ssim", "mae", "latency_ms", "neural_calls"]].agg(["mean", "std", "count"])
    summary.to_csv(args.output / "summary.csv")
    df.groupby(["method", "condition"])[["psnr", "ssim", "latency_ms", "neural_calls"]].mean().to_csv(args.output / "by_condition.csv")
    dominated, failures = plots_and_failures(args.output, df, examples)
    metadata.update(status="complete", finished=datetime.now(ZoneInfo("Asia/Karachi")).isoformat(), cases=len(cases), measurements=len(rows),
                    routes={name: dict(Counter(df[df.method == name].route)) for name in args.methods},
                    dominated_on_nonstatic_noncut=dominated, failure_cases=failures)
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    lines = ["# CPU routing experiment", "", f"Source: `{args.split}`. Data seeds: {args.seeds}; timing repeats: {args.repeats}.",
             "These data seeds are not independent model training runs. Models are frozen. Quality includes fallback frames.", "",
             "| Method | PSNR mean ± sample SD | SSIM mean | Median-pair latency mean ± SD (ms) | Neural calls/pair |", "|---|---|---|---|---|"]
    for name in args.methods:
        group = seed_means[seed_means.method == name]
        sd = lambda key: f"{group[key].std(ddof=1):.2f}" if len(group) > 1 else "n/a"
        lines.append(f"| {name} | {group.psnr.mean():.2f} ± {sd('psnr')} | {group.ssim.mean():.4f} | {group.latency_ms.mean():.2f} ± {sd('latency_ms')} | {group.neural_calls.mean():.3f} |")
    if args.fast_quality:
        lines += ["", f"Quality: all {len(cases)} pairs. Latency: {len(sample)} fixed, randomly selected pairs, "
                  f"{args.repeats} repeats per method/pair. Latency excludes prediction-cache reuse. "
                  "Cached and uncached emitted pixels were checked for exact agreement on the timing subset."]
    lines += ["", "Inspect by_condition.csv: static fixtures can inflate aggregate PSNR (exact matches are capped at 100 dB).",
              "The Pareto plot excludes static/cut fixtures. Cut ground truth uses left hold, a test convention rather than recovered cut timing.",
              "Histogram distances are heuristics, not calibrated probabilities. Low-light/blur/noise/JPEG retain clean midpoint targets.",
              "Synthetic improvements do not establish natural-video accuracy, calibration, or superiority to the RIFE teacher.",
              "Use validation footage to choose thresholds; freeze the config before one final evaluation on untouched sequences.",
              "Inspect failures/ and fill in cause, evidence and proposed fix for at least five cases."]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
