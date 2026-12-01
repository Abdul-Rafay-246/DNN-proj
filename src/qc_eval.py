"""§8.3 QC classifier: compare CE vs focal (val), calibrate the chosen model, Grad-CAM, and (final pass) shift test.

    python -m src.qc_eval                 # development: val only. Chooses the loss, fits T, chooses the reject threshold
    python -m src.qc_eval --final         # + test_id (Vimeo test list) and the SHIFTED corruption set on SNU-FILM content

Steps
  1. CE vs focal: val macro-F1 / high-cost recall / ECE, mean +- std over seeds 0/1/2. The loss with the higher val
     macro-F1 is chosen; its seed-0 model is the final QC model (no picking of the luckiest seed).
  2. Temperature scaling (Guo et al., ICML 2017): one scalar T > 0 divides the logits; fitted on val by minimising NLL.
     It changes confidence, never the predicted class. ECE (15 bins) before / after, reliability diagram.
  3. Rejection: confidence threshold chosen on val as the lowest confidence whose accepted set reaches 99.5% accuracy
     (frames below it go to human review). Reported: coverage and accuracy of accepted frames.
     (First version used 99%, but the classifier is already 99.1% accurate on val, so that rule rejected nothing.
     Tightened on val only, before any test-set evaluation; see NOTES_FOR_VIVA.md.)
  4. Confusion matrix, per-class recall, macro recall on high-cost classes (frozen, glitch), macro F1.
  5. Grad-CAM (Selvaraju et al., ICCV 2017) on the last conv block, 3 val examples per class -> does it look at
     the corruption, or at borders?
  6. --final: test_id = the same synthetic generator on Vimeo TEST frames; shift = SNU-FILM Hard/Extreme frames with
     UNSEEN corruptions (motion blur, real ffmpeg H.264/H.265 re-encodes). Evaluated once, logged.
"""
from __future__ import annotations

import argparse
import json

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

from .datasets import open_split
from .models.frame_qc import build_qc
from .qc_data import CLASSES, HIGH_COST, SIZE, QCSynth, ffmpeg_reencode, make_sample, to_input
from .train_qc import VAL_N, VAL_SEED, confusion, metrics
from .utils import CKPT, RESULTS, git_hash, load_ckpt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS / "qc"
TARGET_ACC = 0.995                 # accuracy required of frames the QC decides on its own (the rest go to review)


def ece(probs, y, n_bins=15):
    conf, pred = probs.max(1)
    bins = torch.linspace(0, 1, n_bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = (pred[m] == y[m]).float().mean().item(), conf[m].mean().item()
            e += m.float().mean().item() * abs(acc - c)
            rows.append((float(c), float(acc), int(m.sum())))
    return e, rows


def fit_temperature(logits, y):
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad(); loss = F.cross_entropy(logits / log_t.exp(), y); loss.backward(); return loss
    opt.step(closure)
    return float(log_t.detach().exp())


def load(name, dev):
    m = build_qc(pretrained=False).to(dev)
    load_ckpt(CKPT / name / "best.pt", m, map_location=dev)
    return m.eval()


@torch.no_grad()
def logits_of(model, X, dev):
    out = []
    for s in range(0, len(X), 100):
        out.append(model(X[s:s + 100].to(dev)).float().cpu())
    return torch.cat(out)


def gradcam(model, x, cls):
    """Grad-CAM on the last feature block: weights = mean gradient of the class score per channel."""
    feats = {}
    h = model.features[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    x = x[None].requires_grad_(True)
    score = model(x)[0, cls]
    g = torch.autograd.grad(score, feats["a"])[0]
    h.remove()
    cam = F.relu((g.mean((2, 3), keepdim=True) * feats["a"]).sum(1))[0]
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear")[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()


def denorm(x6):
    from .qc_data import MEAN, STD
    return np.clip(x6[:3].permute(1, 2, 0).numpy() * STD + MEAN, 0, 1)


def build_shift_set(n_per_class=60, seed=20_000):
    """SNU-FILM Hard/Extreme content (locked, final only) with corruptions never used in training."""
    from .datasets import SnuFilmTriplets
    from .locked import open_locked
    ds = SnuFilmTriplets(open_locked("snu", final=True, purpose="QC classifier shift test (final)"))
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for label in range(len(CLASSES)):
        for _ in range(n_per_class):
            it = ds.items[int(rng.integers(0, len(ds.items)))][1]
            prev, cur = (cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in it[:2])
            if label == 3:                              # real codec: encode prev+cur as a 2-frame clip, decode back
                prev, cur = ffmpeg_reencode([prev, cur], rng)
            h, w = cur.shape[:2]
            y, x = int(rng.integers(0, h - SIZE + 1)), int(rng.integers(0, w - SIZE + 1))
            prev, cur = prev[y:y + SIZE, x:x + SIZE], cur[y:y + SIZE, x:x + SIZE]
            prev, cur = make_sample(prev, cur, label, rng, mode="shift")
            X.append(to_input(prev, cur)); Y.append(label)
    return torch.stack(X), torch.tensor(Y)


def fixed_set(split, n, seed):
    ds = QCSynth(open_split(split), n, fixed=True, base_seed=seed)
    X, Y = zip(*[ds[i] for i in range(n)])
    return torch.stack(X), torch.tensor(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    Xv, Yv = fixed_set("vimeo_val", VAL_N, VAL_SEED)

    # 1. CE vs focal on val
    comp = {}
    for loss in ("qc_ce", "qc_focal"):
        rows = []
        for s in (0, 1, 2):
            p = RESULTS / "runs" / f"{loss}_s{s}" / "metrics.json"
            if p.exists():
                m = metrics(logits_of(load(f"{loss}_s{s}", dev), Xv, dev), Yv)
                rows.append(m)
        if rows:
            comp[loss] = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows])),
                              "n": len(rows)} for k in ("acc", "macro_f1", "high_cost_recall", "nll")}
    chosen = max(comp, key=lambda k: comp[k]["macro_f1"]["mean"])
    model = load(f"{chosen}_s0", dev)

    # 2. temperature + 3. rejection threshold, on val
    lv = logits_of(model, Xv, dev)
    T = fit_temperature(lv, Yv)
    ece_before, rel_before = ece(F.softmax(lv, 1), Yv)
    ece_after, rel_after = ece(F.softmax(lv / T, 1), Yv)
    conf, pred = F.softmax(lv / T, 1).max(1)
    thr = 0.0
    for t in np.linspace(0, 0.999, 1000):                          # lowest threshold with >= 99.5% accepted accuracy
        acc_mask = conf >= t
        if acc_mask.any() and (pred[acc_mask] == Yv[acc_mask]).float().mean() >= TARGET_ACC:
            thr = float(t); break
    calib = {"chosen_loss": chosen, "model": f"{chosen}_s0", "temperature": T, "reject_conf_threshold": thr,
             "git": git_hash()}
    (OUT / "calibration.json").write_text(json.dumps(calib, indent=2))

    def report(X, Y, tag):
        lg = logits_of(model, X, dev)
        m = metrics(lg, Y)
        pr = F.softmax(lg / T, 1)
        c, p = pr.max(1)
        acc_mask = c >= thr
        m.update({"ece_before_T": ece(F.softmax(lg, 1), Y)[0], "ece_after_T": ece(pr, Y)[0],
                  "coverage_at_threshold": float(acc_mask.float().mean()),
                  "accuracy_of_accepted": float((p[acc_mask] == Y[acc_mask]).float().mean()) if acc_mask.any() else None,
                  "confusion": confusion(Y.numpy(), lg.argmax(1).numpy()).tolist()})
        return m

    res = {"comparison_val": comp, "calibration": calib, "val": report(Xv, Yv, "val")}
    if a.final:
        Xt, Yt = fixed_set("vimeo_test", 1000, 30_000)
        res["test_id"] = report(Xt, Yt, "test_id")
        Xs, Ys = build_shift_set()
        res["shift_snu"] = report(Xs, Ys, "shift")
    (OUT / ("qc_results_final.json" if a.final else "qc_results_val.json")).write_text(json.dumps(res, indent=2))

    # ---- figures: reliability (val), confusion matrices, Grad-CAM
    fig, ax = plt.subplots(1, 2 + ("shift_snu" in res), figsize=(6 * (2 + ("shift_snu" in res)), 5))
    for rows, lab in [(rel_before, f"before T (ECE {ece_before:.3f})"), (rel_after, f"after T={T:.2f} (ECE {ece_after:.3f})")]:
        ax[0].plot([r[0] for r in rows], [r[1] for r in rows], "o-", label=lab)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_xlabel("confidence"); ax[0].set_ylabel("accuracy")
    ax[0].set_title("reliability (val)"); ax[0].legend()
    for axi, key in zip(ax[1:], [k for k in ("val", "shift_snu") if k in res]):
        cm = np.array(res[key]["confusion"]); axi.imshow(cm, cmap="Blues")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                axi.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
        axi.set_xticks(range(len(CLASSES)), CLASSES, rotation=30); axi.set_yticks(range(len(CLASSES)), CLASSES)
        axi.set_xlabel("predicted"); axi.set_ylabel("true")
        axi.set_title(f"{key}: macro-F1 {res[key]['macro_f1']:.3f}, high-cost recall {res[key]['high_cost_recall']:.3f}")
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / f"qc_calibration{'_final' if a.final else ''}.png", dpi=120)

    model.float()
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(15, 13))
    for c in range(len(CLASSES)):
        idx = (Yv == c).nonzero().flatten()[:3]
        for k, i in enumerate(idx):
            cam = gradcam(model, Xv[i].to(dev), c)
            img = denorm(Xv[i])
            axes[c, 2 * k].imshow(img); axes[c, 2 * k].set_title(CLASSES[c], fontsize=8)
            axes[c, 2 * k + 1].imshow(img); axes[c, 2 * k + 1].imshow(cam, cmap="jet", alpha=0.45)
            axes[c, 2 * k + 1].set_title("Grad-CAM", fontsize=8)
    for x in axes.flatten():
        x.axis("off")
    fig.tight_layout(); fig.savefig(RESULTS / "figures" / "qc_gradcam.png", dpi=100)
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
