"""§8.1 Stress tests and OOD probes for the final student (and the teacher / frame averaging for reference).

    python -m src.robustness                     # Vimeo val, 300 fixed triplets (development numbers)
    python -m src.robustness --split vimeo_test  # final pass on test_id

Stress tests: the corruption is applied to the two INPUT frames only; the ground truth stays clean, so the PSNR
drop measures how much the corruption hurts interpolation.
  blur        Gaussian blur, sigma 1 / 2 / 3 px
  low light   gamma 1.5 / 2.0 / 3.0 (darker; x -> x**gamma)
  jpeg        JPEG quality 50 / 20 / 10 (OpenCV encoder)
  noise       Gaussian noise, sigma 0.02 / 0.05 / 0.10
  occlusion   a grey square on I1 only (1/8, 1/4, 1/3 of the shorter side), random position
  brightness  I1 multiplied by 1.1 / 1.25 / 1.5 (lighting change between the two inputs)
For each: PSNR of student, teacher and frame averaging, and the student's mean uncertainty (does it rise?).
OOD probes (no ground truth for the first three, so we report the uncertainty and the rejection rate with the val tau):
  scene cut   I0 and I1 from different clips;   noise   two pure-noise frames;   black   two black frames;
  text / HUD  white text + a HUD bar rendered on all three frames (GT has it too), PSNR inside the text box.
Motion bins: PSNR by RAFT motion magnitude of the clean input pair (expect a large drop at large motion).
Writes results/robustness_<split>.json and results/figures/robustness_<split>.png.
"""
from __future__ import annotations

import argparse
import json

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .analysis_common import FINAL_MODEL, batches, open_eval_split, psnr_per_frame, raft_mean, run, subset
from .models.student import load_student
from .models.teacher import RIFETeacher
from .utils import RESULTS, ROOT, git_hash

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LEVELS = {"blur": [1, 2, 3], "low_light": [1.5, 2.0, 3.0], "jpeg": [50, 20, 10], "noise": [0.02, 0.05, 0.10],
          "occlusion": [1 / 8, 1 / 4, 1 / 3], "brightness": [1.1, 1.25, 1.5]}


def gaussian_blur(x, sigma):
    k = int(2 * round(3 * sigma) + 1)
    g = torch.exp(-((torch.arange(k, device=x.device) - k // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)


def jpeg(x, q):
    out = []
    for im in x:
        a = (im.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        enc = cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        out.append(torch.from_numpy(enc[..., ::-1].copy()).permute(2, 0, 1).float() / 255)
    return torch.stack(out).to(x.device)


def corrupt(kind, lvl, i0, i1, g):
    if kind == "blur":
        return gaussian_blur(i0, lvl), gaussian_blur(i1, lvl)
    if kind == "low_light":
        return i0.clamp_min(0) ** lvl, i1.clamp_min(0) ** lvl
    if kind == "jpeg":
        return jpeg(i0, lvl), jpeg(i1, lvl)
    if kind == "noise":
        n = lambda x: (x + lvl * torch.randn(x.shape, generator=g, device="cpu").to(x.device)).clamp(0, 1)
        return n(i0), n(i1)
    if kind == "occlusion":
        i1 = i1.clone(); h, w = i1.shape[-2:]; s = int(min(h, w) * lvl)
        for j in range(len(i1)):
            y, x = (int(torch.randint(0, d - s, (1,), generator=g)) for d in (h, w))
            i1[j, :, y:y + s, x:x + s] = 0.5
        return i0, i1
    if kind == "brightness":
        return i0, (i1 * lvl).clamp(0, 1)
    raise ValueError(kind)


def text_overlay(x):
    """White text + a dark HUD bar (like a game score display), the same on all frames."""
    out = []
    for im in x:
        a = np.ascontiguousarray((im.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        h, w = a.shape[:2]
        cv2.rectangle(a, (0, h - h // 8), (w, h), (20, 20, 20), -1)
        cv2.putText(a, "SCORE 012345  HP 87%", (8, h - h // 32), cv2.FONT_HERSHEY_SIMPLEX, h / 500, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(a, "LIVE 12:34", (w // 3, h // 6), cv2.FONT_HERSHEY_DUPLEX, h / 300, (255, 255, 255), 2, cv2.LINE_AA)
        out.append(torch.from_numpy(a).permute(2, 0, 1).float() / 255)
    return torch.stack(out).to(x.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="vimeo_val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ds = open_eval_split(a.split, a.final, purpose="robustness (final pass)")
    idx = subset(ds, a.n)
    student, teacher = load_student(ROOT / FINAL_MODEL, dev), RIFETeacher().to(dev)
    taus = json.loads((RESULTS / "uncertainty_tau.json").read_text())
    tau, tau_rej = taus["tau"], taus.get("tau_reject", taus["tau"])
    g = torch.Generator().manual_seed(0)

    conds = [("clean", None)] + [(k, l) for k, ls in LEVELS.items() for l in ls]
    acc = {f"{k}@{l}": {"student": [], "teacher": [], "average": [], "u": []} for k, l in conds}
    ood = {k: {"u": [], "psnr": []} for k in ("scene_cut", "noise_pair", "black_pair", "text_hud", "text_hud_textbox")}
    motion, psnr_clean = [], []


    for ids, b, _ in batches(ds, idx, 8):
        I0, GT, I1 = (b[k].to(dev) for k in ("i0", "gt", "i1"))
        for k, l in conds:
            i0, i1 = (I0, I1) if k == "clean" else corrupt(k, l, I0, I1, g)
            o = run(student, i0, i1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                t = teacher(i0, i1)["pred"].float().clamp(0, 1)
            r = acc[f"{k}@{l}"]
            r["student"] += psnr_per_frame(o["pred"], GT).tolist(); r["teacher"] += psnr_per_frame(t, GT).tolist()
            r["average"] += psnr_per_frame(0.5 * (i0 + i1), GT).tolist(); r["u"] += o["b"].flatten(1).mean(1).tolist()
            if k == "clean":
                psnr_clean += psnr_per_frame(o["pred"], GT).tolist()
        # OOD probes
        perm = torch.roll(torch.arange(len(I0)), 1)
        ood["scene_cut"]["u"] += run(student, I0, I1[perm])["b"].flatten(1).mean(1).tolist() if len(I0) > 1 else []
        nz = torch.rand(I0.shape, generator=g).to(dev)
        ood["noise_pair"]["u"] += run(student, nz, torch.rand(I0.shape, generator=g).to(dev))["b"].flatten(1).mean(1).tolist()
        ood["black_pair"]["u"] += run(student, I0 * 0, I1 * 0)["b"].flatten(1).mean(1).tolist()
        T0, TG, T1 = text_overlay(I0), text_overlay(GT), text_overlay(I1)
        o = run(student, T0, T1)
        ood["text_hud"]["u"] += o["b"].flatten(1).mean(1).tolist()
        ood["text_hud"]["psnr"] += psnr_per_frame(o["pred"], TG).tolist()
        h = I0.shape[-2]
        ood["text_hud_textbox"]["psnr"] += psnr_per_frame(o["pred"][..., h - h // 8:, :], TG[..., h - h // 8:, :]).tolist()
        ood["text_hud_textbox"]["u"] += o["b"][..., h - h // 8:, :].flatten(1).mean(1).tolist()
        motion += [raft_mean(I0[j], I1[j]) for j in range(len(I0))]

    clean_u = np.array(acc["clean@None"]["u"])
    res = {"split": a.split, "n": len(idx), "git": git_hash(), "tau_flag": tau, "tau_reject": tau_rej, "stress": {}, "ood": {}}
    for key, r in acc.items():
        res["stress"][key] = {m: float(np.mean(v)) for m, v in r.items()}
        res["stress"][key]["flag_rate"] = float((np.array(r["u"]) > tau).mean())
        res["stress"][key]["reject_rate"] = float((np.array(r["u"]) > tau_rej).mean())
    for k, v in ood.items():
        res["ood"][k] = {"mean_u": float(np.mean(v["u"])), "flag_rate": float((np.array(v["u"]) > tau).mean()),
                         "reject_rate": float((np.array(v["u"]) > tau_rej).mean()),
                         "u_ratio_vs_clean": float(np.mean(v["u"]) / clean_u.mean())}
        if v["psnr"]:
            res["ood"][k]["psnr"] = float(np.mean(v["psnr"]))
    motion, psnr_clean = np.array(motion), np.array(psnr_clean)
    edges = np.quantile(motion, [0, 0.25, 0.5, 0.75, 0.9, 1.0])
    res["motion_bins"] = [{"motion_px": [float(edges[i]), float(edges[i + 1])],
                           "n": int(((motion >= edges[i]) & (motion <= edges[i + 1])).sum()),
                           "psnr": float(psnr_clean[(motion >= edges[i]) & (motion <= edges[i + 1])].mean()),
                           "u": float(clean_u[(motion >= edges[i]) & (motion <= edges[i + 1])].mean())}
                          for i in range(len(edges) - 1)]
    res["spearman_motion_vs_psnr"] = float(spearmanr(motion, psnr_clean).correlation)
    (RESULTS / f"robustness_{a.split}.json").write_text(json.dumps(res, indent=2))

    # ---- figure: degradation curves (student, teacher, average) + uncertainty, and motion bins
    fig, axes = plt.subplots(2, 4, figsize=(20, 8)); axes = axes.flatten()
    for ax, k in zip(axes, LEVELS):
        xs = [0] + list(range(1, 4))
        for m, c in [("student", "#4C72B0"), ("teacher", "#C44E52"), ("average", "gray")]:
            ax.plot(xs, [res["stress"]["clean@None"][m]] + [res["stress"][f"{k}@{l}"][m] for l in LEVELS[k]], "o-", color=c, label=m)
        ax.set_xticks(xs, ["clean"] + [str(l)[:5] for l in LEVELS[k]]); ax.set_title(k); ax.set_ylabel("PSNR (dB)")
        ax2 = ax.twinx(); ax2.plot(xs, [res["stress"]["clean@None"]["u"]] + [res["stress"][f"{k}@{l}"]["u"] for l in LEVELS[k]],
                                   "s:", color="orange", label="student uncertainty"); ax2.set_ylabel("mean b", color="orange")
        ax.legend(fontsize=7, loc="lower left")
    mb = res["motion_bins"]
    axes[6].bar(range(len(mb)), [m["psnr"] for m in mb], color="#4C72B0")
    axes[6].set_xticks(range(len(mb)), [f"{m['motion_px'][0]:.0f}-{m['motion_px'][1]:.0f}" for m in mb], rotation=20)
    axes[6].set_title("PSNR by RAFT motion (px)"); axes[6].set_ylim(min(m["psnr"] for m in mb) - 2, None)
    names = list(res["ood"]); axes[7].bar(range(len(names)), [res["ood"][n]["u_ratio_vs_clean"] for n in names], color="orange")
    axes[7].axhline(1, color="k", lw=1); axes[7].set_xticks(range(len(names)), names, rotation=20)
    axes[7].set_title("OOD: mean uncertainty / clean"); fig.tight_layout()
    fig.savefig(RESULTS / "figures" / f"robustness_{a.split}.png", dpi=110)
    print(json.dumps({k: v for k, v in res.items() if k != "stress"}, indent=1)[:2500])
    for k, v in res["stress"].items():
        print(f"{k:18s} student {v['student']:.2f} teacher {v['teacher']:.2f} avg {v['average']:.2f} u {v['u']:.4f} flag {v['flag_rate']:.2f} reject {v['reject_rate']:.2f}")


if __name__ == "__main__":
    main()
