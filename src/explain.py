"""§8.4 Explainability + shortcut check, and §8.5 failure-case mining, for the final student.

    python -m src.explain                         # Vimeo val
    python -m src.explain --split skip --final    # final pass: locked sets (logged)

1. Panels: I0 | I1 | GT | prediction | |error| | predicted uncertainty b | flow t->0 (colour wheel) | blend mask.
   Shown for the best, a median and the worst frames of the split (by PSNR), so the reader sees the full range.
2. Shortcut check "is it just blending?": using RAFT motion between the inputs (independent of our model),
   pixels are split into STATIC (< 0.5 px) and MOVING (> 2 px). Frame averaging is nearly perfect on static
   pixels and bad on moving ones; a model that merely blends would show the same pattern. We report the PSNR of
   student and averaging on each region type.
3. Failure cases: the N worst frames by PSNR are saved as panels to results/failure_cases/<split>/, with a JSON
   of facts per case (PSNR, motion, uncertainty, the policy's decision). The written diagnosis per case
   (what went wrong, likely cause, a concrete fix) is in results/failure_cases/README.md.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import torch
from torchvision.utils import flow_to_image

from .analysis_common import FINAL_MODEL, batches, open_eval_split, psnr_per_frame, run, subset
from .models.student import load_student
from .utils import RESULTS, ROOT, get_device, git_hash

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@torch.no_grad()
def raft_flow(i0, i1):
    """RAFT flow I0 -> I1 (N,2,H,W), same estimator as the data analysis."""
    import torch.nn.functional as F
    from . import analysis_common as ac
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    if ac._raft is None:
        ac._raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(i0.device).eval()
    h, w = i0.shape[-2:]
    ph, pw = (-h) % 8, (-w) % 8
    a, b = (F.pad(x * 2 - 1, (0, pw, 0, ph), mode="replicate") for x in (i0, i1))
    return ac._raft(a, b, num_flow_updates=12)[-1][..., :h, :w]


def region_psnr(pred, gt, mask):
    m = mask.expand_as(gt)
    if m.sum() == 0:
        return float("nan")
    return float(10 * torch.log10(1 / ((pred - gt)[m] ** 2).mean().clamp_min(1e-10)))


def panel(path, i0, i1, gt, o, title):
    err = (o["pred"] - gt).abs().mean(0)
    flow_img = flow_to_image(o["flow"][:2].float().cpu()).permute(1, 2, 0).numpy()
    ims = [(i0, "I0"), (i1, "I1"), (gt, "ground truth"), (o["pred"], "prediction"),
           (err, "|error|"), (o["b"][0], "uncertainty b"), (flow_img, "flow t→0"), (o["mask"][0], "blend mask (I0 weight)")]
    fig, axes = plt.subplots(2, 4, figsize=(18, 6.2))
    for ax, (im, lab) in zip(axes.flatten(), ims):
        if torch.is_tensor(im):
            im = im.float().cpu()
            im = im.permute(1, 2, 0).numpy() if im.dim() == 3 else im.numpy()
        kw = {"cmap": "magma"} if lab in ("|error|", "uncertainty b") else ({"cmap": "gray", "vmin": 0, "vmax": 1} if "mask" in lab else {})
        if lab == "|error|":
            kw["vmax"] = 0.3
        ax.imshow(np.clip(im, 0, None) if im.ndim == 3 else im, **kw); ax.set_title(lab, fontsize=9); ax.axis("off")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="vimeo_val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n_fail", type=int, default=8)
    a = ap.parse_args()
    dev = get_device()
    ds = open_eval_split(a.split, a.final, purpose="explainability / failure cases (final pass)")
    idx = subset(ds, a.n)
    model = load_student(ROOT / FINAL_MODEL, dev)
    taus = json.loads((RESULTS / "uncertainty_tau.json").read_text())
    bs = 1 if a.split == "snu" else 8

    per, regions = [], {"student_static": [], "average_static": [], "student_moving": [], "average_moving": []}
    for ids, b, items in batches(ds, idx, bs):
        i0, gt, i1 = (b[k].to(dev) for k in ("i0", "gt", "i1"))
        o = run(model, i0, i1)
        avg = 0.5 * (i0 + i1)
        mag = raft_flow(i0, i1).norm(dim=1, keepdim=True)
        ps = psnr_per_frame(o["pred"], gt)
        for j, i in enumerate(ids):
            st, mv = mag[j] < 0.5, mag[j] > 2.0
            for name, m in (("static", st), ("moving", mv)):
                if m.float().mean() > 0.05:                   # region must cover >= 5% of the frame
                    regions[f"student_{name}"].append(region_psnr(o["pred"][j], gt[j], m))
                    regions[f"average_{name}"].append(region_psnr(avg[j], gt[j], m))
            u = float(o["b"][j].mean())
            per.append({"idx": int(i), "psnr": float(ps[j]), "psnr_average": float(psnr_per_frame(avg[j:j + 1], gt[j:j + 1])),
                        "motion_mean_px": float(mag[j].mean()), "motion_p95_px": float(mag[j].flatten().quantile(0.95)),
                        "u": u, "decision": "reject" if u > taus["tau_reject"] else ("flag" if u > taus["tau"] else "insert"),
                        "mode": items[j].get("mode", a.split)})

    # shortcut check + uncertainty vs error summary
    res = {"split": a.split, "n": len(per), "git": git_hash(),
           "shortcut_region_psnr": {k: {"mean": float(np.nanmean(v)), "n_frames": len(v)} for k, v in regions.items()}}
    s = res["shortcut_region_psnr"]
    res["shortcut_verdict"] = ("model beats averaging on MOVING pixels by "
                               f"{s['student_moving']['mean'] - s['average_moving']['mean']:.2f} dB (static: "
                               f"{s['student_static']['mean'] - s['average_static']['mean']:+.2f} dB)")
    out_dir = RESULTS / "failure_cases" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    (RESULTS / "explain").mkdir(exist_ok=True)

    # explanation panels: best, median, worst
    order = sorted(per, key=lambda r: r["psnr"])
    picks = {"best": order[-1], "median": order[len(order) // 2], "worst": order[0]}
    for tag, r in picks.items():
        it = ds[r["idx"]]
        i0, gt, i1 = (it[k][None].to(dev) for k in ("i0", "gt", "i1"))
        o = {k: v[0] for k, v in run(model, i0, i1).items()}
        panel(RESULTS / "explain" / f"{a.split}_{tag}.png", i0[0], i1[0], gt[0], o,
              f"{a.split} {tag}: PSNR {r['psnr']:.2f} dB (averaging {r['psnr_average']:.2f}), motion {r['motion_mean_px']:.1f} px, "
              f"u {r['u']:.4f} -> {r['decision']}")
    # failure cases: the n worst
    fails = order[:a.n_fail]
    for k, r in enumerate(fails):
        it = ds[r["idx"]]
        i0, gt, i1 = (it[kk][None].to(dev) for kk in ("i0", "gt", "i1"))
        o = {kk: v[0] for kk, v in run(model, i0, i1).items()}
        r["panel"] = f"results/failure_cases/{a.split}/fail_{k + 1:02d}_idx{r['idx']}.png"
        panel(ROOT / r["panel"], i0[0], i1[0], gt[0], o,
              f"failure #{k + 1} ({a.split} idx {r['idx']}): PSNR {r['psnr']:.2f} dB (averaging {r['psnr_average']:.2f}), "
              f"motion mean {r['motion_mean_px']:.1f} / p95 {r['motion_p95_px']:.1f} px, u {r['u']:.4f} -> {r['decision']}")
    res["failure_cases"] = fails
    res["frames_caught_by_policy_among_worst"] = float(np.mean([r["decision"] != "insert" for r in fails]))
    (RESULTS / "explain" / f"{a.split}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "failure_cases"}, indent=1))
    for r in fails:
        print(f"idx {r['idx']:5d} PSNR {r['psnr']:.2f} (avg {r['psnr_average']:.2f}) motion {r['motion_mean_px']:.1f}/{r['motion_p95_px']:.1f} u {r['u']:.4f} {r['decision']}")


if __name__ == "__main__":
    main()
