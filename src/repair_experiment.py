"""Paired repair/preservation evaluation using the demo generator's clean 2x reference.

    python -m src.repair_experiment --input videos/test.mp4 --reference videos/test_reference_2x.mp4 \
        --manifest videos/test.json --output results/course_cpu/repair_demo

This tests a synthetic clip with known defect indices, not natural-video QC generalization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch

from .adaptive import AdaptiveInterpolator, RoutingConfig
from .pipeline import System, read_video, write_video
from .utils import ROOT, git_hash


def mse(a, b):
    return float(np.mean(((a.astype(np.float32) - b.astype(np.float32)) / 255) ** 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--policy", type=Path, default=ROOT / "configs/adaptive_cpu.json")
    ap.add_argument("--max_side", type=int, default=640)
    ap.add_argument("--max_seconds", type=float, default=10)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("choose a new output directory")
    if args.max_seconds <= 0 or min(args.max_side, args.threads) < 1:
        ap.error("max_seconds/max_side/threads must be positive")
    data = json.loads(args.manifest.read_text())
    if "defects" not in data or "fps" not in data:
        ap.error("manifest must come from scripts/generate_demo_video.py")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    inputs, fps = read_video(args.input, max_side=args.max_side, max_seconds=args.max_seconds)
    truth, reference_fps = read_video(args.reference, max_side=args.max_side, max_seconds=args.max_seconds)
    if not inputs or abs(reference_fps - 2 * fps) > .02 or abs(data["fps"] - fps) > .02:
        ap.error("reference must be a clean, time-aligned 2x-FPS rendering of this input")
    if len(truth) < 2 * len(inputs) - 1 or truth[0].shape != inputs[0].shape:
        ap.error("reference frames do not align with the input")
    bad = {d["frame"] for d in data["defects"] if d["frame"] < len(inputs)}
    system = System(device="cpu")
    config = RoutingConfig.load(args.policy)
    implementation_files = ["src/adaptive.py", "src/pipeline.py", "checkpoints/final_s0/best.pt",
                            "results/uncertainty_tau.json"]
    if system.qc is not None:
        implementation_files += [f"checkpoints/{system.cal['model']}/best.pt", "results/qc/calibration.json"]
    system.interpolate(inputs[0], inputs[min(1, len(inputs) - 1)])
    system.qc_label(inputs[0], inputs[min(1, len(inputs) - 1)])
    args.output.mkdir(parents=True)
    report = {"git": git_hash(), "input": str(args.input), "reference": str(args.reference),
              "scope": "synthetic clip; known corruption indices; reference independently H.264 encoded",
              "fps": fps, "frames": len(inputs), "resolution": list(inputs[0].shape[:2]),
              "bad_frames": sorted(bad), "threads": args.threads, "policy": config.to_dict(),
              "timer_scope": "QC + repair + all midpoint generation, excluding loading/decoding/encoding/metrics",
              "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "implementation_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                        for name in implementation_files},
              "experiment_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "variants": {}}
    for name in ("original", "uncertainty_veto_only", "repair_veto_only", "adaptive"):
        # Isolate the veto from routing: a one-factor intervention on the original pipeline.
        from dataclasses import replace
        selected = replace(config, static_shortcut=False, cut_guard=False) if name != "adaptive" else config
        if name == "uncertainty_veto_only":
            selected = replace(selected, repair_evidence_guard=False)
        system.router = None if name == "original" else AdaptiveInterpolator(system.interpolate, selected)
        started = time.perf_counter()
        frames, log = system.process(inputs)
        seconds = time.perf_counter() - started
        records = []
        for index, source in enumerate(inputs):
            generated = frames[2 * index]
            before, after = mse(source, truth[2 * index]), mse(generated, truth[2 * index])
            changed = not np.array_equal(source, generated)
            records.append({"input_frame": index, "defective": index in bad, "edited": changed,
                            "mse_before": before, "mse_after": after,
                            "harmful_edit": changed and after > before + 1e-8,
                            "improved": changed and after < before - 1e-8})
        table = pd.DataFrame(records)
        clean, defective = table[~table.defective], table[table.defective]
        edits = table[table.edited]
        original_rows = [r for r in log if r.get("type") == "original"]
        rate = lambda frame, column: float(frame[column].mean()) if len(frame) else None
        report["variants"][name] = {"seconds": seconds, "clean_edit_rate": rate(clean, "edited"),
                                    "clean_harmful_edit_rate": rate(clean, "harmful_edit"),
                                    "defect_edit_recall": rate(defective, "edited"),
                                    "defect_improvement_rate": rate(defective, "improved"),
                                    "edit_precision_for_known_defects": float(edits.defective.mean()) if len(edits) else None,
                                    "input_frame_mse_before": float(table.mse_before.mean()),
                                    "input_frame_mse_after": float(table.mse_after.mean()),
                                    "whole_output_mse": float(np.mean([mse(frame, truth[i]) for i, frame in enumerate(frames)])),
                                    "review_rate_input_frames": sum("FLAGGED" in r["action"] for r in original_rows) / len(inputs),
                                    "edited_input_frames": int(table.edited.sum())}
        table.to_csv(args.output / f"{name}_input_metrics.csv", index=False)
        pd.DataFrame(log).to_csv(args.output / f"{name}_decisions.csv", index=False)
        write_video(args.output / f"{name}.mp4", frames, fps * 2)
        print(name, json.dumps(report["variants"][name]), flush=True)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
