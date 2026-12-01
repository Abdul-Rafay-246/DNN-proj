"""Section 3.4 data analysis: motion, brightness and resolution per split, for the two shift axes.

Writes results/data_analysis.json, results/motion_table.md and results/figures/motion_hist.png.

Motion = optical flow between the two INPUT frames (I0 -> I1). The ground-truth middle frame is never read.
  * main estimator: torchvision RAFT-large (raft_motion). Farneback (motion_stats) is kept only to document
    that it saturates: with frame skip k on test_id, Farneback showed 1.48x motion at k=3, but RAFT showed 2.81x.
  * per triplet: mean flow magnitude over all pixels and its 95th percentile (the fast-moving parts).
  * reported raw (native px) AND normalised by image width and by image diagonal (in % of the image), because
    SNU-FILM is mostly 1280x720 while DAVIS is 854x480. The same physical motion covers more pixels at higher resolution.

Locked sets (snu, skip) are read through open_locked(analysis_only=True): input frames only, no evaluated
model, no quality metric, and every access is logged in results/final_eval_log.txt.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import snu_triplet_lists  # noqa: E402
from src.locked import open_locked  # noqa: E402
from src.utils import DATA, RESULTS  # noqa: E402

N_SAMPLE = {"default": 300, "snu_easy": 150, "snu_medium": 150}    # fixed-seed subsample, for time

_raft = None


def raft_motion(f0: np.ndarray, f1: np.ndarray) -> tuple[float, float]:
    """Mean and 95th-percentile flow magnitude (native px) from torchvision RAFT-large (Teed & Deng, ECCV 2020).

    Why RAFT and not Farneback: on test_id with frame skip k the true motion grows about k-fold, but Farneback
    reported only 1.48x at k=3 and 1.74x at k=5. It saturates on large motion. RAFT is a separate pretrained
    flow model (not our RIFE teacher, and not anything we train), so the measurement stays independent.
    Sanity check: a synthetic 20 px shift measures 20.0 px.
    """
    global _raft
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _raft is None:
        _raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(dev).eval()

    def t(x):
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)

    a, b = t(f0), t(f1)
    h, w = a.shape[-2:]
    ph, pw = (-h) % 8, (-w) % 8
    a, b = F.pad(a, (0, pw, 0, ph), mode="replicate"), F.pad(b, (0, pw, 0, ph), mode="replicate")
    with torch.no_grad():
        flow = _raft(a, b, num_flow_updates=12)[-1][0, :, :h, :w]
    mag = flow.norm(dim=0).cpu().numpy()
    return float(mag.mean()), float(np.percentile(mag, 95))


def motion_stats(f0: np.ndarray, f1: np.ndarray) -> tuple[float, float]:
    """Farneback flow (classical). Kept only to document that it saturates; RAFT is used for the report."""
    g0 = cv2.cvtColor(cv2.resize(f0, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(cv2.resize(f1, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, pyr_scale=0.5, levels=6, winsize=21,
                                        iterations=3, poly_n=7, poly_sigma=1.5, flags=0)
    mag = np.linalg.norm(flow, axis=2) * 2.0
    return float(mag.mean()), float(np.percentile(mag, 95))


def analyse(name, pairs):
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(pairs))[:N_SAMPLE.get(name, N_SAMPLE["default"])]
    rows = []
    for i in idx:
        f0, f1 = pairs[i]()
        m, p = raft_motion(f0, f1)
        h, w = f0.shape[:2]
        diag = (h * h + w * w) ** 0.5
        rows.append((m, p, 100 * m / w, 100 * p / w, 100 * m / diag, 100 * p / diag, f0.mean(), f"{w}x{h}"))
    a = np.array([r[:7] for r in rows], dtype=float)
    res = sorted({r[7] for r in rows})
    med = lambda c: float(np.median(a[:, c]))
    s = {"n_triplets_total": len(pairs), "n_analysed": len(idx), "resolutions": res,
         "motion_px": {"median": med(0), "mean": float(a[:, 0].mean()), "p90": float(np.percentile(a[:, 0], 90))},
         "motion_p95_px_median": med(1),
         "motion_pct_width": {"median": med(2), "p95_median": med(3)},
         "motion_pct_diag": {"median": med(4), "p95_median": med(5)},
         "brightness_mean": float(a[:, 6].mean()), "brightness_std": float(a[:, 6].std()),
         "_px": a[:, 0].tolist(), "_pct_diag": a[:, 4].tolist()}
    print(f"{name:12s} n={len(idx):3d} px median {s['motion_px']['median']:6.1f} (p95 {s['motion_p95_px_median']:6.1f}) | "
          f"%width {s['motion_pct_width']['median']:5.2f} | %diag {s['motion_pct_diag']['median']:5.2f} | "
          f"bright {s['brightness_mean']:.0f} | res {res[:3]}{'...' if len(res) > 3 else ''}", flush=True)
    return s


def cached_pairs(d: Path):
    fr, tr = np.load(d / "frames.npy", mmap_mode="r"), np.load(d / "triplets.npy")
    return [lambda a=a, c=c: (np.asarray(fr[a]), np.asarray(fr[c])) for a, _, c in tr]


def main():
    out = {}
    for split, folder in [("vimeo_train", "vimeo_train"), ("vimeo_val", "vimeo_val"), ("vimeo_test", "vimeo_test"),
                          ("davis_dev78", None)]:
        if split == "davis_dev78":            # the 78 development clips (train + val), context only
            pairs = cached_pairs(DATA / "processed" / "train") + cached_pairs(DATA / "processed" / "val")
        elif (DATA / "processed" / folder / "frames.npy").exists():
            pairs = cached_pairs(DATA / "processed" / folder)
        else:
            print(f"{split}: not built yet, skipped"); continue
        out[split] = analyse(split, pairs)
    for lock, key in [("davis_test", "davis_test"), ("skip", "skip_k3")]:
        root = open_locked(lock, analysis_only=True, purpose="data analysis: input-frame motion (RAFT)")
        out[key] = analyse(key, cached_pairs(root))
    root = open_locked("snu", analysis_only=True, purpose="data analysis: input-frame motion (RAFT)")
    rd = lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    for mode in ["easy", "medium", "hard", "extreme"]:
        items = snu_triplet_lists(root, (mode,))
        out[f"snu_{mode}"] = analyse(f"snu_{mode}", [lambda p=p: (rd(p[0]), rd(p[2])) for _, p in items])

    # ---- figure: raw px and % of diagonal side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    show = [(k, c) for k, c in [("vimeo_train", "#4C72B0"), ("vimeo_test", "#55A868"), ("davis_test", "#937860"),
                                ("skip_k3", "#8172B3"), ("snu_hard", "#DD8452"), ("snu_extreme", "#C44E52")] if k in out]
    for ax, key, lab in [(axes[0], "_px", "mean flow I0→I1 per triplet (native px)"),
                         (axes[1], "_pct_diag", "mean flow I0→I1 per triplet (% of image diagonal)")]:
        vals = np.concatenate([out[k][key] for k, _ in show])
        bins = np.logspace(np.log10(max(vals.min(), 1e-2)), np.log10(vals.max()), 40)
        for k, c in show:
            ax.hist(out[k][key], bins=bins, histtype="step", lw=2, density=True, label=k, color=c)
        ax.set_xscale("log"); ax.set_xlabel(lab); ax.set_ylabel("density")
    axes[0].legend(); fig.suptitle("Motion (RAFT): training data vs the shifted test sets")
    fig.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / "motion_hist.png", dpi=130)

    # ---- markdown table for the report
    lines = ["| Set | Shift axis | Resolution | Median motion (px) | p95 motion (px) | Median % width | Median % diagonal |",
             "|---|---|---|---|---|---|---|"]
    axis = {"vimeo_train": "training data", "vimeo_val": "tuning", "vimeo_test": "in-distribution (test_id)",
            "davis_dev78": "context only (used in development)", "davis_test": "LOCKED: real-world video / source",
            "skip_k3": "LOCKED: motion (same scenes as davis_test)", "snu_easy": "context", "snu_medium": "context",
            "snu_hard": "LOCKED: camera/resolution", "snu_extreme": "LOCKED: camera/resolution"}
    for k, v in out.items():
        r = v["resolutions"]
        lines.append(f"| {k} | {axis[k]} | {r[0] if len(r) == 1 else 'mixed, mostly 1280×720'} | "
                     f"{v['motion_px']['median']:.1f} | {v['motion_p95_px_median']:.1f} | "
                     f"{v['motion_pct_width']['median']:.2f} | {v['motion_pct_diag']['median']:.2f} |")
    (RESULTS / "motion_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for v in out.values():
        v.pop("_px"); v.pop("_pct_diag")
    (RESULTS / "data_analysis.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
