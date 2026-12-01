"""Train the bad-frame QC classifier (§4.4). One run = one loss x one seed.

    python -m src.train_qc --config qc_ce.yaml --set seed=1
    python scripts/run_all.py qc            # CE and focal, seeds 0/1/2

Loss comparison (the one small comparison the brief asks for):
  * class-weighted cross-entropy: high-cost classes (frozen, glitch) weight 2, others 1;
  * focal loss (Lin et al., ICCV 2017), gamma = 2, same class weights: down-weights easy examples.
Training data: synthetic corruptions of Vimeo TRAIN frames, generated on the fly (new samples every step).
Precision: FP32. A first round with bf16 autocast crashed natively in 3 of 7 runs (abort inside backward;
likely the bf16 depthwise-conv backward on sm_120). MobileNetV3-Small is small, so FP32 costs little.
Validation: a FIXED set of 1,000 samples from Vimeo VAL (200 per class), the same for every run.
Model choice (CE vs focal) uses val macro-F1 only.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .datasets import open_split
from .models.frame_qc import build_qc
from .qc_data import CLASSES, HIGH_COST, QCSynth
from .utils import CKPT, Run, count_params, load_config, save_ckpt, seed_everything, worker_init_fn

VAL_N, VAL_SEED = 1000, 10_000


def class_weights(cfg, dev):
    w = torch.ones(len(CLASSES), device=dev)
    w[HIGH_COST] = cfg["loss"]["high_cost_weight"]
    return w


def qc_loss(logits, y, cfg, w):
    if cfg["loss"]["name"] == "ce":
        return F.cross_entropy(logits, y, weight=w)
    logp = F.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)       # focal
    return (-(1 - logp.exp()) ** cfg["loss"]["gamma"] * logp * w[y]).sum() / w[y].sum()


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); L, Y = [], []
    for x, y in loader:
        L.append(model(x.to(dev)).float().cpu())
        Y.append(y)
    model.train()
    return torch.cat(L), torch.cat(Y)


def confusion(y, p, k=len(CLASSES)):
    """cm[true, predicted] counts."""
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y, p), 1)
    return cm


def metrics(logits, y):
    p = logits.argmax(1).numpy(); y = y.numpy()
    cm = confusion(y, p)
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1)           # recall per class = correct / true count
    prec = cm.diagonal() / np.maximum(cm.sum(0), 1)          # precision per class = correct / predicted count
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"acc": float((p == y).mean()), "macro_f1": float(f1.mean()),
            "high_cost_recall": float(rec[HIGH_COST].mean()), "recall_per_class": dict(zip(CLASSES, rec.tolist())),
            "nll": float(F.cross_entropy(logits, torch.from_numpy(y)))}


def train(cfg, name):
    seed_everything(cfg["seed"])
    dev = torch.device("cuda")
    tr, va = open_split("vimeo_train"), open_split("vimeo_val")
    n_iter, bs = cfg["train"]["iters"], cfg["train"]["batch"]
    loader = DataLoader(QCSynth(tr, n_iter * bs), batch_size=bs, num_workers=cfg["train"]["num_workers"],
                        worker_init_fn=worker_init_fn, persistent_workers=cfg["train"]["num_workers"] > 0, pin_memory=False)
    val_loader = DataLoader(QCSynth(va, VAL_N, fixed=True, base_seed=VAL_SEED), batch_size=100, num_workers=2)
    model = build_qc().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["train"]["lr"], total_steps=n_iter, pct_start=0.1)
    w = class_weights(cfg, dev)
    run = Run(name, cfg)
    run.log(f"params {count_params(model) / 1e6:.2f}M")
    t0, hist = time.time(), []
    for step, (x, y) in enumerate(loader):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        loss = qc_loss(model(x), y, cfg, w)          # FP32: bf16 autocast crashed (native abort in backward), see notes
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        hist.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            run.log(f"it {step + 1}/{n_iter} loss {np.mean(hist[-100:]):.4f}")
    minutes = (time.time() - t0) / 60
    logits, y = predict(model, val_loader, dev)
    m = metrics(logits, y)
    save_ckpt(CKPT / name / "best.pt", model, step=n_iter, extra={"cfg": cfg})
    torch.save({"logits": logits, "y": y}, CKPT / name / "val_logits.pt")
    run.save_metrics({"train_minutes": minutes, **{f"val_{k}": v for k, v in m.items()}, "finished": True})
    run.log(f"done: val {json.dumps(m)}")
    print(name, f"val acc {m['acc']:.3f} macroF1 {m['macro_f1']:.3f} high-cost recall {m['high_cost_recall']:.3f} "
                f"({minutes:.1f} min)", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    train(cfg, a.name or f"{cfg['name']}_s{cfg['seed']}")


if __name__ == "__main__":
    main()
