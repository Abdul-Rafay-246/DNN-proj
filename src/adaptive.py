"""Interpretable CPU routing; thresholds are hypotheses until validated on held-out video.

The underlying student is unchanged. Routing never sees a target middle frame.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class RoutingConfig:
    static_threshold: float = 0.003
    cut_change_threshold: float = 0.20
    cut_hist_threshold: float = 0.65
    tiles: int = 8
    static_shortcut: bool = True
    spatial_guard: bool = True
    cut_guard: bool = True
    uncertainty_guard: bool = True
    veto_uncertain_repairs: bool = True
    repair_evidence_guard: bool = True
    repair_residual_threshold: float = 2.0
    freeze_match_threshold: float = 0.001

    def __post_init__(self):
        for name in ("static_threshold", "cut_change_threshold", "cut_hist_threshold", "freeze_match_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not isinstance(self.tiles, int) or self.tiles < 1:
            raise ValueError("tiles must be a positive integer")
        if not math.isfinite(self.repair_residual_threshold) or self.repair_residual_threshold < 0:
            raise ValueError("repair_residual_threshold must be finite and nonnegative")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as source:
            data = json.load(source)
        return cls(**data["policy"])

    def to_dict(self):
        return asdict(self)


def routing_signals(f0, f1, tiles=8):
    if f0.shape != f1.shape or f0.ndim != 3 or f0.shape[2] != 3:
        raise ValueError("routing requires equal-sized HxWx3 RGB frames")
    difference = np.abs(f0.astype(np.float32) - f1.astype(np.float32)).mean(axis=2) / 255
    h, w = difference.shape
    # Native-resolution tiles: a small moving object must not vanish in a global mean.
    tile_values = [float(block.mean()) for row in np.array_split(difference, min(tiles, h), axis=0)
                   for block in np.array_split(row, min(tiles, w), axis=1)]
    histograms = [cv2.calcHist([np.ascontiguousarray(f)], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
                  .reshape(-1) / (h * w) for f in (f0, f1)]
    return {"global_change": float(difference.mean()), "max_tile_change": max(tile_values),
            "hist_distance": float(np.abs(histograms[0] - histograms[1]).sum() / 2)}


class AdaptiveInterpolator:
    def __init__(self, full_interpolator, config=None):
        self.full = full_interpolator
        self.config = config or RoutingConfig()

    def interpolate(self, f0, f1):
        c = self.config
        signals = routing_signals(f0, f1, c.tiles)
        if c.cut_guard and signals["global_change"] >= c.cut_change_threshold and signals["hist_distance"] >= c.cut_hist_threshold:
            return {"frame": f0.copy(), "u": None, "decision": "reject", "route": "cut_hold",
                    "reason": "large pixel and colour-histogram changes; hold the preceding endpoint",
                    "neural_calls": 0, **signals}
        change = signals["max_tile_change"] if c.spatial_guard else signals["global_change"]
        if c.static_shortcut and change <= c.static_threshold:
            average = ((f0.astype(np.float32) + f1.astype(np.float32)) / 2).round().astype(np.uint8)
            return {"frame": average, "u": None, "decision": "insert", "route": "static_blend",
                    "reason": "all tiles below the change threshold" if c.spatial_guard else "global mean below the change threshold",
                    "neural_calls": 0, **signals}
        result = self.full(f0, f1)
        if not c.uncertainty_guard:
            result = {**result, "decision": "insert"}
        return {**result, "route": "student", "reason": "motion requires the learned model",
                "neural_calls": 1, **signals}


def emitted_frame(result, preceding):
    """Score the actual output, including the duplicate fallback for rejected predictions."""
    return preceding if result["decision"] == "reject" else result["frame"]


def repair_evidence(candidate, observed, uncertainty, size=224):
    """Observed/candidate residual divided by predicted MAE, on the QC crop/resize.

    This is a heuristic consistency ratio, not a calibrated hypothesis-test p-value.
    """
    h, w = observed.shape[:2]
    if min(h, w) >= size:
        y, x = (h - size) // 2, (w - size) // 2
        candidate, observed, uncertainty = (f[y:y + size, x:x + size] for f in (candidate, observed, uncertainty))
    else:
        candidate, observed, uncertainty = (cv2.resize(f, (size, size)) for f in (candidate, observed, uncertainty))
    residual = float(np.abs(candidate.astype(np.float32) - observed.astype(np.float32)).mean() / 255)
    predicted_mae = float(uncertainty.mean())
    return {"repair_residual": residual, "repair_predicted_mae": predicted_mae,
            "repair_evidence_ratio": residual / max(predicted_mae, 1e-8)}
