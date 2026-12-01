"""§8.2 Uncertainty: is the predicted per-pixel Laplace scale b informative, and can we reject bad frames with it?

    python -m src.uncertainty_eval                          # Vimeo val: all metrics AND choose the threshold tau
    python -m src.uncertainty_eval --split vimeo_test       # apply the val tau (final pass, test_id)
    python -m src.uncertainty_eval --split snu --final      # locked sets only with --final (logged)

Per frame we compare
  * predicted uncertainty u = mean of b over the frame. For a Laplace distribution, E|x - mu| = b, so u is directly
    the model's guess of the frame's mean absolute error (MAE). That makes a reliability plot possible;
  * a free deep ensemble: the 3 seed models of the final config disagree more where the task is hard.
    u_ens = mean over pixels of the std of the 3 predictions;
  * the true error: MAE and PSNR against the ground truth.
Metrics
  * Spearman rho(u, MAE)                       (target >= 0.4);
  * sparsification curves + AUSE (Ilg et al., ECCV 2018), per pixel and per frame: remove the most uncertain
    first; the oracle removes the truly worst first. AUSE = area between the two curves (0 = perfect ranking);
  * reliability: frames binned by predicted MAE vs their observed MAE;
  * decision policy, two thresholds chosen on VAL only and then frozen:
      u <= tau_flag (80th percentile of val u)        -> insert the generated frame             ("keep / auto")
      tau_flag < u <= tau_reject                      -> insert it, but flag for human review   ("flag")
      u > tau_reject (99th percentile of val u)       -> do NOT insert; blend fallback + flag    ("reject")
    Why two: on val, the model's frame beats a blend in 99.4% of the 20% most uncertain frames, so replacing all
    of them with blends would LOWER quality. Only extreme, OOD-level uncertainty (scene cuts, noise) justifies not
    inserting. Reported: coverage, accepted-set PSNR gain (the brief's "reject 20%" metric), the risk-coverage
    curve, the policy's action counts, and how many val-built scene cuts the reject threshold catches.
Shortcut check: is b just an edge detector? Pixel-level Spearman of b with the image gradient vs with the true error.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import torch
from scipy.stats import spearmanr

from .analysis_common import ENSEMBLE, FINAL_MODEL, batches, open_eval_split, psnr_per_frame, run, subset
from .models.student import load_student
from .utils import RESULTS, ROOT, git_hash

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FRACS = np.linspace(0, 0.95, 20)
REJECT_FRAC = 0.20
TAU_FILE = RESULTS / "uncertainty_tau.json"


def pixel_sparsification(b, err, stride=2):
    """Mean remaining MAE after removing the top-f pixels, ranked by b (model) and by err (oracle). One frame."""
    b, err = b[..., ::stride, ::stride].flatten(), err[..., ::stride, ::stride].flatten()
    n = len(err)
    by_b, by_e = err[torch.argsort(b, descending=True)], err[torch.argsort(err, descending=True)]
    cs_b, cs_e = torch.cumsum(by_b.flip(0), 0).flip(0), torch.cumsum(by_e.flip(0), 0).flip(0)   # suffix sums
    out_b, out_e = [], []
    for f in FRACS:
        k = int(f * n)
        out_b.append(float(cs_b[k] / (n - k))); out_e.append(float(cs_e[k] / (n - k)))
    return np.array(out_b), np.array(out_e)


def frame_sparsification(u, mae):
    order_u, order_o = np.argsort(-u), np.argsort(-mae)
    n = len(u)
    cu = [mae[order_u[int(f * n):]].mean() for f in FRACS]
    co = [mae[order_o[int(f * n):]].mean() for f in FRACS]
    return np.array(cu), np.array(co)


def ause(curve, oracle):
    return float(np.trapezoid(curve - oracle, FRACS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="vimeo_val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="subset size (default: whole split)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    ds = open_eval_split(a.split, a.final, purpose="uncertainty evaluation (final pass)")
    idx = subset(ds, a.n)
    bs = 1 if a.split == "snu" else 8
    model = load_student(ROOT / FINAL_MODEL, dev)
    ens = [load_student(ROOT / p, dev) for p in ENSEMBLE]

    U, Uens, MAE, PSNR, PSNR_AVG, MODE = [], [], [], [], [], []
    sp_b, sp_o, edge_rho, err_rho = [], [], [], []
    rng = np.random.default_rng(0)
    for ids, b, items in batches(ds, idx, bs):
        i0, gt, i1 = (b[k].to(dev) for k in ("i0", "gt", "i1"))
        o = run(model, i0, i1)
        err = (o["pred"] - gt).abs().mean(1, keepdim=True)                       # per-pixel MAE over RGB
        preds = torch.stack([run(m, i0, i1)["pred"] for m in ens])
        U += o["b"].flatten(1).mean(1).tolist()
        Uens += preds.std(0).flatten(1).mean(1).tolist()
        MAE += err.flatten(1).mean(1).tolist()
        PSNR += psnr_per_frame(o["pred"], gt).tolist()
        PSNR_AVG += psnr_per_frame(0.5 * (i0 + i1), gt).tolist()
        MODE += [it.get("mode", a.split) for it in items]
        gy, gx = torch.gradient(o["pred"].mean(1), dim=(1, 2))
        grad = (gx ** 2 + gy ** 2).sqrt()
        for j in range(len(ids)):
            cb, co = pixel_sparsification(o["b"][j].mean(0), err[j, 0])
            sp_b.append(cb); sp_o.append(co)
            if len(edge_rho) < 200:                                             # 200 frames x 2,000 pixels
                pix = rng.choice(err[j, 0].numel(), 2000, replace=False)
                bb, ee, gg = (t.flatten()[pix].cpu().numpy() for t in (o["b"][j].mean(0), err[j, 0], grad[j]))
                edge_rho.append(spearmanr(bb, gg).correlation); err_rho.append(spearmanr(bb, ee).correlation)

    U, Uens, MAE, PSNR, PSNR_AVG = map(np.array, (U, Uens, MAE, PSNR, PSNR_AVG))
    pc_b, pc_o = np.mean(sp_b, 0), np.mean(sp_o, 0)
    fc_u, fc_o = frame_sparsification(U, MAE)
    fe_u, _ = frame_sparsification(Uens, MAE)
    res = {"split": a.split, "n": len(U), "git": git_hash(), "model": FINAL_MODEL, "ensemble": ENSEMBLE,
           "psnr_mean": float(PSNR.mean()),
           "spearman_u_vs_mae": float(spearmanr(U, MAE).correlation),
           "spearman_u_vs_psnr": float(spearmanr(U, PSNR).correlation),
           "spearman_ensemble_vs_mae": float(spearmanr(Uens, MAE).correlation),
           "ause_pixel": ause(pc_b, pc_o), "ause_frame": ause(fc_u, fc_o), "ause_frame_ensemble": ause(fe_u, fc_o),
           "calibration_ratio_observed_over_predicted_mae": float(MAE.mean() / U.mean()),
           "shortcut_pixel_spearman_b_vs_gradient": float(np.nanmean(edge_rho)),
           "shortcut_pixel_spearman_b_vs_error": float(np.nanmean(err_rho)),
           "curves": {"fracs": FRACS.tolist(), "pixel_model": pc_b.tolist(), "pixel_oracle": pc_o.tolist(),
                      "frame_model": fc_u.tolist(), "frame_oracle": fc_o.tolist(), "frame_ensemble": fe_u.tolist()}}

    # ---- rejection threshold: chosen on val only, then frozen
    if a.split == "vimeo_val":
        tau = float(np.quantile(U, 1 - REJECT_FRAC))
        TAU_FILE.write_text(json.dumps({"tau": tau, "tau_flag": tau, "tau_reject": float(np.quantile(U, 0.99)),
                                        "chosen_on": "vimeo_val", "flag_frac_on_val": REJECT_FRAC,
                                        "reject_quantile_on_val": 0.99,
                                        "definition": "u = mean predicted Laplace b of the frame; flag if u > tau_flag; "
                                                      "do not insert (blend fallback) if u > tau_reject",
                                        "git": git_hash()}, indent=2))
    taus = json.loads(TAU_FILE.read_text())
    tau, tau_rej = taus["tau"], taus["tau_reject"]
    acc = U <= tau
    sys_psnr = np.where(acc, PSNR, PSNR_AVG)                  # rejected -> fall back to blending (and flag)
    cov = np.linspace(0.1, 1.0, 19)
    order = np.argsort(U)
    res["rejection"] = {"tau": tau, "coverage": float(acc.mean()), "psnr_all": float(PSNR.mean()),
                        "psnr_accepted": float(PSNR[acc].mean()), "psnr_rejected": float(PSNR[~acc].mean()) if (~acc).any() else None,
                        "accepted_gain_db": float(PSNR[acc].mean() - PSNR.mean()),
                        "system_psnr_with_blend_fallback": float(sys_psnr.mean()),
                        "rejected_frames_where_blend_beats_model": float((PSNR_AVG[~acc] > PSNR[~acc]).mean()) if (~acc).any() else None,
                        "risk_coverage": {"coverage": cov.tolist(),
                                          "psnr_accepted": [float(PSNR[order[:max(1, int(c * len(U)))]].mean()) for c in cov],
                                          "psnr_oracle": [float(np.sort(PSNR)[::-1][:max(1, int(c * len(U)))].mean()) for c in cov]}}
    act = np.where(U > tau_rej, "reject", np.where(U > tau, "flag", "insert"))
    policy_psnr = np.where(U > tau_rej, PSNR_AVG, PSNR)
    res["policy"] = {"tau_flag": tau, "tau_reject": tau_rej,
                     "fractions": {k: float((act == k).mean()) for k in ("insert", "flag", "reject")},
                     "psnr_of_inserted_unflagged": float(PSNR[act == "insert"].mean()) if (act == "insert").any() else None,
                     "psnr_of_flagged": float(PSNR[act == "flag"].mean()) if (act == "flag").any() else None,
                     "system_psnr": float(policy_psnr.mean())}
    if a.split == "vimeo_val":                       # scene cuts built from val pairs: does tau_reject catch them?
        cut_u = []
        for s in range(0, len(idx) - 8, 8):
            i0 = torch.stack([ds[i]["i0"] for i in idx[s:s + 8]]).to(dev)
            i1 = torch.stack([ds[i]["i1"] for i in idx[s + 8:s + 16]]).to(dev) if s + 16 <= len(idx) else None
            if i1 is not None:
                cut_u += run(model, i0, i1)["b"].flatten(1).mean(1).tolist()
        cut_u = np.array(cut_u)
        res["policy"]["val_scene_cuts"] = {"n": len(cut_u), "rejected": float((cut_u > tau_rej).mean()),
                                           "flagged_or_rejected": float((cut_u > tau).mean())}
    if a.split == "snu":
        res["by_mode"] = {m: {"psnr": float(PSNR[np.array(MODE) == m].mean()),
                              "coverage": float(acc[np.array(MODE) == m].mean())} for m in sorted(set(MODE))}
    (RESULTS / "uncertainty").mkdir(parents=True, exist_ok=True)
    (RESULTS / "uncertainty" / f"{a.split}.json").write_text(json.dumps(res, indent=2))
    np.savez(RESULTS / "uncertainty" / f"{a.split}_per_frame.npz", u=U, u_ens=Uens, mae=MAE, psnr=PSNR, psnr_avg=PSNR_AVG)

    # ---- figures
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    ax[0].plot(FRACS, pc_b, label=f"model b (AUSE {res['ause_pixel']:.4f})"); ax[0].plot(FRACS, pc_o, "k--", label="oracle")
    ax[0].set_title("pixel sparsification"); ax[0].set_xlabel("fraction of pixels removed"); ax[0].set_ylabel("MAE of remaining")
    ax[1].plot(FRACS, fc_u, label=f"mean b (AUSE {res['ause_frame']:.4f})")
    ax[1].plot(FRACS, fe_u, label=f"3-seed ensemble (AUSE {res['ause_frame_ensemble']:.4f})")
    ax[1].plot(FRACS, fc_o, "k--", label="oracle"); ax[1].set_title("frame sparsification")
    ax[1].set_xlabel("fraction of frames removed")
    q = np.quantile(U, np.linspace(0, 1, 11)); bins = np.clip(np.digitize(U, q[1:-1]), 0, 9)
    pm = [U[bins == k].mean() for k in range(10)]; om = [MAE[bins == k].mean() for k in range(10)]
    ax[2].plot(pm, om, "o-", label="observed"); lim = max(max(pm), max(om)) * 1.05
    ax[2].plot([0, lim], [0, lim], "k--", label="perfect calibration"); ax[2].set_title("reliability (per-frame MAE)")
    ax[2].set_xlabel("predicted MAE = mean b"); ax[2].set_ylabel("observed MAE")
    rc = res["rejection"]["risk_coverage"]
    ax[3].plot(rc["coverage"], rc["psnr_accepted"], label="reject by uncertainty")
    ax[3].plot(rc["coverage"], rc["psnr_oracle"], "k--", label="oracle")
    ax[3].axhline(PSNR.mean(), color="gray", ls=":", label="no rejection")
    ax[3].axvline(res["rejection"]["coverage"], color="r", ls="-.", label=f"tau from val (coverage {res['rejection']['coverage']:.2f})")
    ax[3].set_title("risk-coverage"); ax[3].set_xlabel("coverage (fraction of frames inserted)"); ax[3].set_ylabel("PSNR of accepted")
    for x in ax:
        x.legend(fontsize=8)
    fig.suptitle(f"Uncertainty on {a.split}: Spearman(u, MAE) = {res['spearman_u_vs_mae']:.3f}")
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / f"uncertainty_{a.split}.png", dpi=120)
    print(json.dumps({k: v for k, v in res.items() if k != "curves"}, indent=1, default=lambda x: None)[:3000])


if __name__ == "__main__":
    main()
