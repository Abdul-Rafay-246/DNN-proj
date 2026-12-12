"""Explain a user-supplied pair without datasets, RAFT downloads or a GPU.

    python -m src.explain_pair --video videos/test.mp4 --index 12 --output results/pair_explanation
    python -m src.explain_pair --frame0 left.png --frame1 right.png --output results/pair_explanation

QC Grad-CAM explains the SECOND INPUT's defect class. Flow/mask explain the
interpolator; predicted uncertainty is a risk estimate, not an attribution map.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.utils import flow_to_image

from .adaptive import AdaptiveInterpolator, RoutingConfig
from .attribution import gradcam
from .pipeline import System
from .qc_data import CLASSES, to_input
from .utils import ROOT, git_hash


def read_pair(args):
    if args.video:
        import imageio_ffmpeg
        reader = imageio_ffmpeg.read_frames(str(args.video))
        try:
            meta = next(reader)
            w, h = meta["size"]
            selected = []
            for index, raw in enumerate(reader):
                if index in (args.index, args.index + 1):
                    selected.append(np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy())
                if index >= args.index + 1:
                    break
        finally:
            reader.close()
        if len(selected) != 2:
            raise ValueError("video does not contain the requested pair")
    else:
        selected = [np.asarray(Image.open(path).convert("RGB")) for path in (args.frame0, args.frame1)]
    if selected[0].shape != selected[1].shape:
        raise ValueError("both frames must have the same dimensions")
    h, w = selected[0].shape[:2]
    scale = min(1, args.max_side / max(h, w))
    if scale < 1:
        selected = [cv2.resize(f, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
                    for f in selected]
    return selected


def explain_qc(system, f0, f1):
    if system.qc is None:
        raise ValueError("QC calibration/checkpoint missing; install the included QC assets")
    previous, current = system.qc_crops(f0, f1)
    x = to_input(previous, current).to(system.dev)
    with torch.no_grad():
        logits = system.qc(x[None])[0] / system.cal["temperature"]
        probability = logits.softmax(0)
        cls = int(probability.argmax())
    cam = gradcam(system.qc, x, cls)
    n = max(1, round(cam.size * .2))
    top = np.argsort(cam.reshape(-1), kind="stable")[-n:]
    random = np.random.default_rng(0).choice(cam.size, n, replace=False)
    interventions = {}
    for name, positions in (("top_cam", top), ("random", random)):
        changed = current.copy().reshape(-1, 3)
        changed[positions] = current.mean((0, 1)).round().astype(np.uint8)
        changed = changed.reshape(current.shape)
        with torch.no_grad():
            score = (system.qc(to_input(previous, changed)[None].to(system.dev))[0] / system.cal["temperature"]).softmax(0)[cls]
        interventions[name + "_probability_drop"] = float(probability[cls]) - float(score)
    with torch.no_grad():
        no_difference = x.clone()
        no_difference[3:] = 0
        removed = (system.qc(no_difference[None])[0] / system.cal["temperature"]).softmax(0)[cls]
    return current, cam, {"explained_input": "second endpoint frame (not the generated midpoint)",
                         "class": CLASSES[cls], "confidence": float(probability[cls]),
                         "probabilities": {name: float(p) for name, p in zip(CLASSES, probability)},
                         "cam_nonzero": bool(cam.max() > 0), "masked_fraction": n / cam.size,
                         **interventions,
                         "faithfulness_gap": interventions["top_cam_probability_drop"] - interventions["random_probability_drop"],
                         "difference_channel_probability_drop": float(probability[cls] - removed),
                         "interpretation": "A nonzero map and positive faithfulness gap support this one-example localization. Zero maps/negative gaps are reported, not hidden. Masking is an artificial intervention, not proof of causality."}


def sensitivity(system, f0, f1, prediction, grid):
    """How much does masking each input tile change the central output ROI?"""
    h, w = f0.shape[:2]
    values = np.zeros((grid, grid), dtype=np.float32)
    roi = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    for y in range(grid):
        for x in range(grid):
            region = (slice(y * h // grid, (y + 1) * h // grid), slice(x * w // grid, (x + 1) * w // grid))
            a, b = f0.copy(), f1.copy()
            for image in (a, b):
                image[region] = image.mean((0, 1)).round().astype(np.uint8)
            altered = system.interpolate(a, b)["frame"]
            values[y, x] = np.abs(altered[roi].astype(float) - prediction[roi].astype(float)).mean() / 255
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--frame0", type=Path)
    ap.add_argument("--frame1", type=Path)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--max_side", type=int, default=640)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--occlusion-grid", type=int, default=4, help="0 skips VFI sensitivity; 4 runs 16 interventions.")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--policy", type=Path, default=ROOT / "configs/adaptive_cpu.json")
    args = ap.parse_args()
    if (args.frame0 is not None) != (args.frame1 is not None):
        ap.error("--frame0 and --frame1 must be supplied together")
    if args.index < 0 or min(args.max_side, args.threads) < 1 or not 0 <= args.occlusion_grid <= 8:
        ap.error("index must be nonnegative, max_side/threads positive, occlusion-grid in [0,8]")
    if args.output.exists():
        ap.error("output directory already exists; choose a new one")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    try:
        f0, f1 = read_pair(args)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if args.occlusion_grid > min(f0.shape[:2]) or min(f0.shape[:2]) < 4:
        ap.error("input is too small for the requested explanation")
    system = System(device="cpu")
    result = system.interpolate(f0, f1, details=True)
    crop, cam, qc = explain_qc(system, f0, f1)
    routed = AdaptiveInterpolator(system.interpolate, RoutingConfig.load(args.policy)).interpolate(f0, f1)
    report = {"git": git_hash(), "source": str(args.video or args.frame0), "video_index": args.index if args.video else None,
              "shape": list(f0.shape), "qc": qc,
              "interpolation": {"u": result["u"], "decision": result["decision"],
                                "tau_flag": system.taus["tau"], "tau_reject": system.taus["tau_reject"],
                                "uncertainty_is_not_attribution": True},
              "routing": {k: v for k, v in routed.items() if k not in ("frame", "b", "flow", "mask")}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    overlay = np.clip(crop.astype(float) / 255 * .6 + plt.get_cmap("jet")(cam)[..., :3] * .4, 0, 1)
    flow = flow_to_image(torch.from_numpy(result["flow"][:2])).permute(1, 2, 0).numpy()
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    panels = [(f0, "left endpoint", {}), (f1, "right endpoint", {}),
              (result["frame"], "raw neural midpoint", {}), (result["b"], "predicted risk b (not attribution)", {"cmap": "magma"}),
              (flow, "midpoint -> left optical flow", {}), (result["mask"], "blend mask: weight of left", {"cmap": "gray", "vmin": 0, "vmax": 1}),
              (cam, "QC Grad-CAM on second input crop", {"cmap": "jet", "vmin": 0, "vmax": 1}),
              (overlay, f"QC: {qc['class']} ({qc['confidence']:.3f})", {})]
    for ax, (image, title, kwargs) in zip(axes.flatten(), panels):
        ax.imshow(image, **kwargs); ax.set_title(title, fontsize=9); ax.axis("off")
    fig.suptitle(f"VFI decision: {result['decision']}; adaptive route: {routed['route']}; QC explains an input defect class")
    fig.tight_layout()
    args.output.mkdir(parents=True)
    fig.savefig(args.output / "explanation.png", dpi=120); plt.close(fig)
    Image.fromarray(result["frame"]).save(args.output / "midpoint.png")
    if args.occlusion_grid:
        values = sensitivity(system, f0, f1, result["frame"], args.occlusion_grid)
        report["vfi_sensitivity"] = {"values": values.tolist(), "output_roi_fraction": [0.25, 0.25, 0.75, 0.75],
                                     "meaning": "MAE change in central output ROI after masking each input tile in both endpoints; sensitivity, not ground-truth error"}
        fig, ax = plt.subplots(figsize=(6, 4))
        heat = ax.imshow(values, cmap="magma")
        ax.set_title("VFI input-tile sensitivity on central output ROI")
        fig.colorbar(heat, ax=ax, label="output change / 255")
        fig.tight_layout(); fig.savefig(args.output / "sensitivity.png", dpi=120); plt.close(fig)
    (args.output / "explanation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved explanation, midpoint and diagnostics to {args.output.resolve()}")
    print(f"QC Grad-CAM faithfulness gap: {qc['faithfulness_gap']:+.4f}; negative values indicate an unsuccessful diagnostic.")


if __name__ == "__main__":
    main()
