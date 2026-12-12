"""Shared helpers for the analysis scripts (uncertainty, robustness, explainability, failure cases).

open_eval_split(split, final)  -> dataset for any registered split, or "snu" (SNU-FILM Hard+Extreme, locked);
                                  locked sets raise without final=True, exactly like evaluate.py.
subset(ds, n, seed)            -> fixed random subset of indices (same for every model / condition).
run(model, i0, i1)             -> prediction, per-pixel Laplace scale b, flow and blend mask (FP16 autocast,
                                  the same setting as our standard evaluation).
"""
from __future__ import annotations

import numpy as np
import torch

from .datasets import SnuFilmTriplets, open_split
from .locked import open_locked

FINAL_MODEL = "checkpoints/final_s0/best.pt"
ENSEMBLE = ["checkpoints/abl_loss_l1_s0/best.pt", "checkpoints/abl_loss_l1_s1/best.pt",
            "checkpoints/abl_loss_l1_s2/best.pt"]      # same config as the final model, 3 seeds (1,500 it each)


def open_eval_split(split: str, final: bool = False, purpose: str = "analysis"):
    if split == "snu":
        return SnuFilmTriplets(open_locked("snu", final=final, purpose=purpose))
    return open_split(split, final=final)


def subset(ds, n: int | None, seed: int = 0) -> list[int]:
    idx = np.random.default_rng(seed).permutation(len(ds))
    return sorted(idx[:n].tolist()) if n else list(range(len(ds)))


def batches(ds, idx, bs=8):
    """Yield (indices, dict of stacked tensors). Same-size items only; SNU-FILM uses bs=1 (mixed sizes)."""
    for s in range(0, len(idx), bs):
        items = [ds[i] for i in idx[s:s + bs]]
        yield idx[s:s + bs], {k: torch.stack([it[k] for it in items]) for k in ("i0", "gt", "i1")}, items


@torch.no_grad()
def run(model, i0, i1):
    with torch.autocast("cuda", dtype=torch.float16, enabled=i0.device.type == "cuda"):
        out = model(i0, i1)
    return {"pred": out["pred"].float().clamp(0, 1), "b": out["log_b"].float().exp(),
            "flow": out["flow"].float(), "mask": out["mask"].float()}


def psnr_per_frame(pred, gt):
    mse = (pred - gt).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


_raft = None


@torch.no_grad()
def raft_mean(f0: torch.Tensor, f1: torch.Tensor) -> float:
    """Mean RAFT-large flow magnitude (px) between two 3,H,W frames in [0,1]. Same estimator as analyze_data.py."""
    global _raft
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    if _raft is None:
        _raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(f0.device).eval()
    a, b = (x[None].float() * 2 - 1 for x in (f0, f1))
    h, w = a.shape[-2:]
    ph, pw = (-h) % 8, (-w) % 8
    a, b = F.pad(a, (0, pw, 0, ph), mode="replicate"), F.pad(b, (0, pw, 0, ph), mode="replicate")
    flow = _raft(a, b, num_flow_updates=12)[-1][0, :, :h, :w]
    return float(flow.norm(dim=0).mean())
