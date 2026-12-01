"""Train the student VFI model from a YAML config.

    python -m src.train_vfi --config student_base.yaml --name base_s0 --set seed=0
    python -m src.train_vfi --config student_base.yaml --probe 100        # timing probe only (section 5.0)

What happens:
  * random crops of DAVIS train triplets with augmentation; bf16 autocast; AdamW with a cosine LR schedule;
  * if loss.distill > 0, the frozen RIFE teacher runs on the same crop and the student also imitates its output;
  * every train.val_every iterations: PSNR on a FIXED subset of 128 val triplets (full frames, 448x256 on Vimeo).
    The best checkpoint by val PSNR is kept (= early stopping on val; the test sets are never touched);
  * at the end: full evaluation of the best checkpoint on VAL only (results/eval/student_<name>__<val>.csv)
    and results/runs/<name>/metrics.json with finished=True (run_all.py uses that to skip finished runs).
  * crash-safe: checkpoints/<name>/last.pt is written every train.ckpt_every iterations; re-running the same
    command resumes from it.
"""
import argparse
import math
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .datasets import open_split
from .losses import total_loss
from .metrics import psnr
from .models.student import build_student
from .utils import CKPT, ROOT, Run, count_params, get_device, load_ckpt, load_config, save_ckpt, seed_everything, worker_init_fn

AMP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def infinite(loader):
    while True:
        for b in loader:
            yield b


def lr_at(step, cfg):
    """Linear warm-up (10% of the run, at most 100 it), then cosine decay from lr to lr_min."""
    t = cfg["train"]
    wu = min(100, max(1, t["iters"] // 10))
    if step < wu:
        return t["lr"] * (step + 1) / wu
    p = (step - wu) / max(1, t["iters"] - wu)
    return t["lr_min"] + 0.5 * (t["lr"] - t["lr_min"]) * (1 + math.cos(math.pi * p))


@torch.no_grad()
def quick_val(model, loader, device, amp_dtype):
    """PSNR on the fixed val subset + mean flow magnitude (a collapse detector: ~0 px flow = the model only
    averages the frames, which is what happened in our first runs)."""
    model.eval()
    vals, mags = [], []
    for b in loader:
        i0, gt, i1 = (b[k].to(device) for k in ("i0", "gt", "i1"))
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(i0, i1)
        vals.append(psnr(out["pred"].float(), gt))
        mags.append(out["flow"][:, :2].float().norm(dim=1).mean().item())
    model.train()
    return float(torch.cat(vals).mean()), float(np.mean(mags))


def train(cfg, name, probe=0):
    seed_everything(cfg["seed"])
    device = get_device()
    dcfg, tcfg = cfg["data"], cfg["train"]
    amp_dtype = AMP[tcfg["amp_dtype"]]

    ds = open_split(dcfg["train_split"], crop=dcfg["crop"], augment=dcfg["augment"])
    g = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(ds, batch_size=tcfg["batch"], shuffle=True, drop_last=True, generator=g,
                        num_workers=dcfg["num_workers"], pin_memory=True, persistent_workers=dcfg["num_workers"] > 0,
                        worker_init_fn=worker_init_fn)
    val_ds = open_split(dcfg["val_split"])
    val_idx = np.random.default_rng(123).permutation(len(val_ds))[:128]          # fixed subset, same for all runs
    val_loader = DataLoader(Subset(val_ds, val_idx.tolist()), batch_size=4, num_workers=0)

    model = build_student(cfg["model"]).to(device)      # pruned teacher weights unless model.init == "scratch"
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    teacher = None
    if cfg["loss"].get("distill", 0) or cfg["loss"].get("distill_flow", 0):
        from .models.teacher import RIFETeacher
        teacher = RIFETeacher().to(device)

    run = None if probe else Run(name, cfg)
    ck_dir = CKPT / name
    start, best = 0, -1.0
    if not probe and (ck_dir / "last.pt").exists():
        start = load_ckpt(ck_dir / "last.pt", model, opt, map_location=device)
        best = torch.load(ck_dir / "last.pt", map_location="cpu", weights_only=False)["extra"].get("best", -1.0)
        run.log(f"resumed from step {start}")
    if run:
        run.log(f"params {count_params(model) / 1e6:.2f}M, train triplets {len(ds)}, cfg {cfg}")

    iters = probe or tcfg["iters"]
    it = infinite(loader)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0, t_data, hist = time.time(), 0.0, []
    for step in range(start, iters):
        td = time.time()
        b = next(it)
        i0, gt, i1 = (b[k].to(device, non_blocking=True) for k in ("i0", "gt", "i1"))
        t_data += time.time() - td
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, cfg)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            t_out = teacher(i0, i1) if teacher is not None else None
            out = model(i0, i1)
            loss, parts = total_loss(out, gt, cfg["loss"], t_out)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 10.0))
        opt.step()
        hist.append(float(loss.detach()))

        if probe and step == 9:                       # exclude cuDNN autotune / worker start-up from the timing
            torch.cuda.synchronize(); t0, t_data = time.time(), 0.0
        if run and (step + 1) % 50 == 0:
            run.log(f"it {step + 1}/{iters} loss {np.mean(hist[-50:]):.4f} {parts} lr {lr_at(step, cfg):.2e}")
        if run and ((step + 1) % tcfg["val_every"] == 0 or step + 1 == iters):
            v, fmag = quick_val(model, val_loader, device, amp_dtype)
            if v > best:
                best = v
                save_ckpt(ck_dir / "best.pt", model, step=step + 1, extra={"cfg": cfg, "val_psnr_subset": v})
            run.log(f"it {step + 1}: val(128) PSNR {v:.2f} (best {best:.2f}), mean flow {fmag:.2f}px")
            run.save_metrics({f"val128_psnr@{step + 1}": v, f"val128_flowmag@{step + 1}": fmag})
        if run and ((step + 1) % tcfg["ckpt_every"] == 0 or step + 1 == iters):
            save_ckpt(ck_dir / "last.pt", model, opt, step=step + 1, extra={"cfg": cfg, "best": best})

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    if probe:
        n = iters - 10
        return {"it_per_s": n / elapsed, "s_per_it": elapsed / n, "data_wait_frac": t_data / elapsed,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30, "params_M": count_params(model) / 1e6,
                "final_loss": float(np.mean(hist[-10:]))}

    from .evaluate import evaluate
    res = {"train_minutes": elapsed / 60, "best_val128_psnr": best, "params_M": count_params(model) / 1e6,
           "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
    # Development rule: only VAL is evaluated during development. Test sets are evaluated later, in one
    # separate final pass over the chosen models (test_id) and with --final (locked shift sets).
    s = evaluate(f"student:{ck_dir / 'best.pt'}", dcfg["val_split"])
    res.update({f"val_{k}": s[k] for k in ("psnr", "ssim", "lpips")})
    res["finished"] = True
    run.save_metrics(res)
    run.log(f"done: {res}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="student_base.yaml")
    ap.add_argument("--name", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.iters=500 seed=1")
    ap.add_argument("--probe", type=int, default=0, help="only time this many iterations")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.probe:
        r = train(cfg, "probe", probe=a.probe)
        print({k: round(v, 4) for k, v in r.items()})
        return
    train(cfg, a.name or f"{cfg.get('name', 'run')}_s{cfg['seed']}")


if __name__ == "__main__":
    sys.exit(main())
