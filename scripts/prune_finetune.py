"""Phase 3, strategy 3: magnitude pruning (torch.nn.utils.prune) of the final student + a 3-minute fine-tune.

    python scripts/prune_finetune.py          # also called automatically at the start of scripts/efficiency.py

What it does, for amount = 30% and 50%:
  1. load the final student (checkpoints/final_s0/best.pt);
  2. global UNSTRUCTURED L1 pruning: across all conv weights, the given fraction with the smallest |w| is set to 0;
  3. measure val PSNR right after pruning (no fine-tune);
  4. fine-tune for a fixed 3 minutes of wall-clock time with the final config's losses (L1 + distillation from the
     teacher + Laplace NLL), lr 2e-5 (small: we only repair, not retrain). The pruning masks stay active during the
     fine-tune, so pruned weights remain exactly 0;
  5. make the pruning permanent (prune.remove) and save checkpoints/final_prune{30,50}/best.pt.
Why "unstructured" as well: our width study already IS structured pruning (whole channels removed). Unstructured
pruning shows the other side: zeros inside dense tensors do NOT make a GPU conv faster (the kernels are dense),
they only help if the weights are stored sparse/compressed. efficiency.py measures this directly.
Only VAL is used. Results: results/prune_finetune.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import open_split  # noqa: E402
from src.losses import total_loss  # noqa: E402
from src.models.student import load_student  # noqa: E402
from src.models.teacher import RIFETeacher  # noqa: E402
from src.utils import CKPT, RESULTS, save_ckpt, seed_everything, worker_init_fn  # noqa: E402

AMOUNTS = (0.3, 0.5)
FINETUNE_SECONDS, LR = 180, 2e-5


def conv_params(model):
    return [(m, "weight") for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))]


def sparsity(model):
    ws = [m.weight for m, _ in conv_params(model)]
    return float(sum((w == 0).sum().item() for w in ws) / sum(w.numel() for w in ws))


def finetune(model, cfg, teacher, dev, seconds):
    seed_everything(0)
    ds = open_split("vimeo_train", crop=cfg["data"]["crop"], augment=cfg["data"]["augment"])
    dl = DataLoader(ds, batch_size=cfg["train"]["batch"], shuffle=True, drop_last=True, num_workers=2,
                    pin_memory=True, worker_init_fn=worker_init_fn, generator=torch.Generator().manual_seed(0))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=cfg["train"]["weight_decay"])
    model.train()
    t0, steps, losses = time.time(), 0, []
    while time.time() - t0 < seconds:
        for b in dl:
            i0, gt, i1 = (b[k].to(dev, non_blocking=True) for k in ("i0", "gt", "i1"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(i0, i1)
                loss, _ = total_loss(out, gt, cfg["loss"], teacher(i0, i1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            steps += 1; losses.append(float(loss.detach()))
            if time.time() - t0 >= seconds:
                break
    model.eval()
    return steps, float(np.mean(losses[-20:]))


def main(force=False):
    import src.evaluate as E
    dev = torch.device("cuda")
    src_ckpt = CKPT / "final_s0" / "best.pt"
    cfg = torch.load(src_ckpt, map_location="cpu", weights_only=False)["extra"]["cfg"]
    out_path = RESULTS / "prune_finetune.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    teacher = None
    for a in AMOUNTS:
        key = f"prune{int(a * 100)}"
        dst = CKPT / f"final_{key}" / "best.pt"
        if key in res and dst.exists() and not force:
            print(f"{key}: done already"); continue
        teacher = teacher or RIFETeacher().to(dev)
        model = load_student(src_ckpt, dev)
        prune.global_unstructured(conv_params(model), pruning_method=prune.L1Unstructured, amount=a)
        # evaluate pruned-only: save a temporary permanent copy
        tmp = CKPT / f"final_{key}_noft" / "best.pt"
        m2 = load_student(src_ckpt, dev)
        prune.global_unstructured(conv_params(m2), pruning_method=prune.L1Unstructured, amount=a)
        for m, n in conv_params(m2):
            prune.remove(m, n)
        save_ckpt(tmp, m2, extra={"cfg": cfg, "note": f"{key}, no fine-tune"})
        noft = E.evaluate(f"student:{tmp}", "vimeo_val")
        del m2
        steps, last_loss = finetune(model, cfg, teacher, dev, FINETUNE_SECONDS)
        for m, n in conv_params(model):
            prune.remove(m, n)
        save_ckpt(dst, model, extra={"cfg": cfg, "note": f"{key} + {FINETUNE_SECONDS}s fine-tune, lr {LR}"})
        ft = E.evaluate(f"student:{dst}", "vimeo_val")
        res[key] = {"amount": a, "conv_sparsity": sparsity(model), "val_no_finetune": noft, "val_finetuned": ft,
                    "finetune_steps": steps, "finetune_seconds": FINETUNE_SECONDS, "lr": LR, "last_loss": last_loss}
        print(key, {k: v for k, v in res[key].items()}, flush=True)
        out_path.write_text(json.dumps(res, indent=2))
        del model; torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    main(force="--force" in sys.argv)
