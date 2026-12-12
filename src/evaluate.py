"""Evaluate interpolation methods on a split, at full resolution, per frame.

    python -m src.evaluate --methods duplicate average teacher --splits vimeo_val vimeo_test
    python -m src.evaluate --methods teacher --splits snu skip davis_test --final   # LOCKED: only at the very end

Outputs:
  results/eval/<method>__<split>.csv   one row per triplet (psnr, ssim, lpips)  -> used for binning, failure mining
  results/eval/summary.json            mean of each metric per (method, split)

Methods:
  duplicate - output = I0 (what a player does when a frame is missing)
  average   - output = 0.5*I0 + 0.5*I1 (cross-fade, causes "ghosting" when things move)
  teacher   - pretrained RIFE v4.26 (frozen)
  student:<ckpt path> - our model (added once trained)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .datasets import SnuFilmTriplets, open_split
from .locked import open_locked
from .metrics import all_metrics
from .utils import RESULTS, get_device, seed_everything

EVAL_DIR = RESULTS / "eval"


def build_method(name: str, device):
    if name == "duplicate":
        return lambda i0, i1: i0
    if name == "average":
        return lambda i0, i1: 0.5 * (i0 + i1)
    if name == "farneback":
        from .baselines import farneback_midpoint
        def classical(i0, i1):
            a, b = (x.detach().float().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                    for x in (i0, i1))
            import numpy as np
            pred = np.stack([farneback_midpoint(x, y) for x, y in zip(a, b)])
            return torch.from_numpy(pred).permute(0, 3, 1, 2).to(i0.device).float() / 255
        return classical
    if name == "teacher":
        from .models.teacher import RIFETeacher
        t = RIFETeacher().to(device)
        return lambda i0, i1: t(i0, i1)["pred"]
    if name.startswith("student:"):
        from .models.student import load_student
        s = load_student(name.split(":", 1)[1], device)
        return lambda i0, i1: s(i0, i1)["pred"]
    raise ValueError(name)


def get_loader(split: str, final: bool):
    if split == "snu":
        root = open_locked("snu", final=final, purpose="final evaluation on SNU-FILM hard+extreme")
        ds, bs = SnuFilmTriplets(root), 1          # mixed resolutions -> batch 1
    else:
        ds, bs = open_split(split, final=final), 8   # locked splits (davis_test, skip) raise without --final
    # Cached splits are memory-mapped, so reading is cheap and worker processes (slow to spawn on Windows)
    # are not worth it. SNU-FILM decodes PNGs, so it keeps 2 workers.
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2 if split == "snu" else 0)


@torch.no_grad()
def evaluate(method: str, split: str, final: bool = False, amp: bool = True) -> dict:
    device = get_device()
    fn = build_method(method, device)
    rows, t0 = [], time.time()
    for batch in get_loader(split, final):
        i0, gt, i1 = (batch[k].to(device, non_blocking=True) for k in ("i0", "gt", "i1"))
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            pred = fn(i0, i1)
        m = all_metrics(pred.float().clamp(0, 1), gt)
        for j in range(len(i0)):
            row = {"idx": int(batch["idx"][j]), **{k: float(v[j]) for k, v in m.items()}}
            if "mode" in batch:
                row["mode"] = batch["mode"][j]
            rows.append(row)
    df = pd.DataFrame(rows)
    # student tag = run folder name of the checkpoint (pathlib, so Windows backslashes work too)
    tag = method if not method.startswith("student:") else "student_" + Path(method.split(":", 1)[1]).parent.name
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVAL_DIR / f"{tag}__{split}.csv", index=False)
    summ = {k: float(df[k].mean()) for k in ("psnr", "ssim", "lpips")}
    summ.update(n=len(df), seconds=round(time.time() - t0, 1))
    if "mode" in df:
        summ["by_mode"] = {m: float(g["psnr"].mean()) for m, g in df.groupby("mode")}
    path = EVAL_DIR / "summary.json"
    allsum = json.loads(path.read_text()) if path.exists() else {}
    allsum[f"{tag}__{split}"] = summ
    path.write_text(json.dumps(allsum, indent=2))
    print(f"{tag:12s} {split:8s} PSNR {summ['psnr']:.2f}  SSIM {summ['ssim']:.4f}  LPIPS {summ['lpips']:.4f}  "
          f"(n={summ['n']}, {summ['seconds']}s)", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["duplicate", "average", "teacher"])
    ap.add_argument("--splits", nargs="+", default=["vimeo_val"],
                    help="names from src.datasets.SPLITS, or 'snu'. Development numbers come from *_val only.")
    ap.add_argument("--final", action="store_true", help="required for LOCKED sets: snu, skip, davis_test")
    args = ap.parse_args()
    seed_everything(0)
    for s in args.splits:
        for m in args.methods:
            evaluate(m, s, final=args.final)


if __name__ == "__main__":
    sys.exit(main())
