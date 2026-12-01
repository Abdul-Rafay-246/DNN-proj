"""Phase 3 efficiency study: accuracy vs size vs speed for the teacher and the pruned + distilled students.

    python scripts/efficiency.py

For each model (RIFE teacher; student width 1.0 / 0.75 / 0.5 after the 5,000-iteration final schedule) it measures:
  * params, GFLOPs per interpolated frame at 448x256 (torch.utils.flop_counter; 1 multiply-add = 2 FLOPs);
  * latency, batch 1, at 448x256 (Vimeo), 854x480 (DAVIS) and 1280x720 (SNU-FILM), in FP32 and in FP16
    (weights and inputs cast to half). 20 warm-up + 100 timed runs, CUDA-synchronised, cudnn.benchmark on;
    we report the median and the 90th percentile;
  * peak GPU memory at 1280x720, FP16;
  * Vimeo VAL PSNR/SSIM/LPIPS with FP16 autocast (our standard eval) and with FP32, to measure the cost of FP16;
  * "pruned, not fine-tuned": the same student right after structured pruning (teacher weights copied, no training),
    so the report can show how much of the pruning loss the distillation fine-tune recovers;
  * magnitude pruning (torch.nn.utils.prune, 30% / 50% of conv weights + 3-min fine-tune, scripts/prune_finetune.py,
    run first from here) as two more models;
  * CPU latency (FP32, 448x256 and 1280x720; 3 warm-up + 10 timed runs, because CPU runs are slow);
  * uncertainty calibration of every student: Spearman rho between per-frame predicted uncertainty (mean Laplace b)
    and per-frame true error (mean |pred - gt|) on val, to see whether compression hurts calibration.
Padding: the models pad inputs internally to a multiple of 64 (needed by the 1/16-scale flow block); 720 -> 768.
Only VAL is used here (development rule). Writes results/efficiency.json, results/efficiency.md, results/figures/pareto.png.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.evaluate as E  # noqa: E402
from src.models.student import StudentVFI, init_from_teacher, load_student  # noqa: E402
from src.models.teacher import RIFETeacher  # noqa: E402
from src.utils import CKPT, RESULTS, count_params, cuda_timer, git_hash, save_ckpt  # noqa: E402

RES = {"448x256": (256, 448), "854x480": (480, 854), "1280x720": (720, 1280)}
CPU_RES = ("448x256", "1280x720")
STUDENTS = {"student w1.0": ("final_s0", 1.0), "student w0.75": ("final_w075_s0", 0.75),
            "student w0.5": ("final_w05_s0", 0.5)}
# slim refinement/uncertainty head (1/4 resolution, 16 ch): added after the first efficiency run showed that the
# full head costs more FLOPs than the pruned blocks save. "Pruned only" is identical to the full-head one (both
# heads start at zero), so it is not repeated.
SLIM = {"slim w1.0": "final_slim_w10_s0", "slim w0.75": "final_slim_w075_s0", "slim w0.5": "final_slim_w05_s0"}
THROUGHPUT = {"1280x720_b8": (8, 720, 1280), "448x256_b32": (32, 256, 448)}   # batched FP16: frames per second
WARM, REPS = 20, 100
CPU_WARM, CPU_REPS = 3, 10
PRUNED = {"w1.0 + 30% magnitude pruning": "final_prune30", "w1.0 + 50% magnitude pruning": "final_prune50"}
TARGET_MS, TARGET_PARAMS_M = 100, 25


def flops(fn, h, w, dev):
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.rand(1, 3, h, w, device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x, x)
    return fc.get_total_flops() / 1e9


def latency(fn, h, w, dev, dtype, warm=WARM, reps=REPS):
    torch.manual_seed(0)
    a, b = torch.rand(1, 3, h, w, device=dev, dtype=dtype), torch.rand(1, 3, h, w, device=dev, dtype=dtype)
    t = []
    with torch.no_grad():
        for _ in range(warm):
            fn(a, b)
        for _ in range(reps):
            with cuda_timer(t):
                fn(a, b)
    t.sort()
    return {"median_ms": statistics.median(t), "p90_ms": t[int(0.9 * len(t))]}


def peak_mem(fn, h, w, dev, dtype):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    a = torch.rand(1, 3, h, w, device=dev, dtype=dtype)
    with torch.no_grad():
        fn(a, a)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20


def val_psnr_pure_half(net, dev):
    """Val PSNR with the model itself in half precision (weights, activations, warp grid) = exactly what we time.
    Our standard eval uses FP16 *autocast*, which keeps some ops (e.g. grid_sample) in FP32."""
    from src.datasets import open_split
    from src.metrics import psnr
    ds, vals = open_split("vimeo_val"), []
    dl = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=0)
    net.half()
    with torch.no_grad():
        for b in dl:
            i0, gt, i1 = (b[k].to(dev) for k in ("i0", "gt", "i1"))
            pred = net(i0.half(), i1.half())["pred"].float().clamp(0, 1)
            vals += psnr(pred, gt).tolist()
    net.float()
    return sum(vals) / len(vals)


def uncertainty_rho(net, dev):
    """Spearman rho between per-frame mean predicted b and per-frame mean absolute error on Vimeo val."""
    from scipy.stats import spearmanr
    from src.datasets import open_split
    dl = torch.utils.data.DataLoader(open_split("vimeo_val"), batch_size=8, num_workers=0)
    u, e = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in dl:
            i0, gt, i1 = (b[k].to(dev) for k in ("i0", "gt", "i1"))
            out = net(i0, i1)
            u += out["log_b"].float().exp().flatten(1).mean(1).tolist()
            e += (out["pred"].float().clamp(0, 1) - gt).abs().flatten(1).mean(1).tolist()
    return float(spearmanr(u, e).correlation)


def make_fn(model, key="pred"):
    return lambda a, b: model(a, b)[key]


def val_metrics(method, tag_dir=None, amp=True):
    """Vimeo val via the standard evaluate(). FP32 runs go to a separate folder so they never overwrite FP16 results."""
    if tag_dir is not None:
        old, E.EVAL_DIR = E.EVAL_DIR, tag_dir
    try:
        return E.evaluate(method, "vimeo_val", amp=amp)
    finally:
        if tag_dir is not None:
            E.EVAL_DIR = old


def main():
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    fp32_dir = RESULTS / "eval_fp32"
    out = {"git": git_hash(), "warmup": WARM, "reps": REPS, "gpu": torch.cuda.get_device_name(0), "models": {}}

    # magnitude pruning + 3-min fine-tune (skips work already done)
    import importlib.util
    spec = importlib.util.spec_from_file_location("prune_finetune", ROOT / "scripts" / "prune_finetune.py")
    pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
    out["prune_finetune"] = pf.main()

    # "pruned, not fine-tuned" checkpoints: teacher weights copied into the pruned structure, refine head zero
    for name, (run, w) in STUDENTS.items():
        zs = CKPT / f"pruned_only_w{str(w).replace('.', '')}" / "best.pt"
        if not zs.exists():
            m = StudentVFI(width=w, uncertainty=True)
            init_from_teacher(m)
            save_ckpt(zs, m, extra={"cfg": {"model": {"width": w, "uncertainty": True}}, "note": "pruned, no training"})

    models = {"RIFE teacher": "teacher", **{n: f"student:{CKPT / r / 'best.pt'}" for n, (r, _) in STUDENTS.items()},
              **{n: f"student:{CKPT / r / 'best.pt'}" for n, r in PRUNED.items()},
              **{n: f"student:{CKPT / r / 'best.pt'}" for n, r in SLIM.items() if (CKPT / r / "best.pt").exists()}}
    for name, method in models.items():
        print(f"== {name}", flush=True)
        if method == "teacher":
            net = RIFETeacher().to(dev).eval()
        else:
            net = load_student(method.split(":", 1)[1], dev)
        r = {"params_M": count_params(net) / 1e6, "gflops_448x256": flops(make_fn(net), 256, 448, dev)}
        r["val_fp16"] = val_metrics(method)
        r["val_fp32"] = val_metrics(method, fp32_dir, amp=False)
        r["val_psnr_pure_fp16"] = val_psnr_pure_half(net, dev)
        r["latency"] = {}
        for res, (h, w) in RES.items():
            net.float()
            r["latency"][f"{res}_fp32"] = latency(make_fn(net), h, w, dev, torch.float32)
            net.half()
            r["latency"][f"{res}_fp16"] = latency(make_fn(net), h, w, dev, torch.float16)
        r["throughput_fps"] = {}
        for k, (bs, h, w) in THROUGHPUT.items():                   # batched: closer to offline video processing
            a, b = torch.rand(bs, 3, h, w, device=dev, dtype=torch.float16), torch.rand(bs, 3, h, w, device=dev, dtype=torch.float16)
            t = []
            with torch.no_grad():
                for _ in range(5):
                    net(a, b)
                for _ in range(30):
                    with cuda_timer(t):
                        net(a, b)
            r["throughput_fps"][k] = bs * 1000 / statistics.median(t)
        r["peak_mem_MB_720p_fp16"] = peak_mem(make_fn(net), 720, 1280, dev, torch.float16)
        net.float()
        cpu = torch.device("cpu"); net.to(cpu)
        for res in CPU_RES:
            h, w = RES[res]
            r["latency"][f"{res}_cpu_fp32"] = latency(make_fn(net), h, w, cpu, torch.float32, CPU_WARM, CPU_REPS)
        net.to(dev)
        if method != "teacher":
            r["uncertainty_spearman_val"] = uncertainty_rho(net, dev)
        if name in STUDENTS:
            w = STUDENTS[name][1]
            zs = CKPT / f"pruned_only_w{str(w).replace('.', '')}" / "best.pt"
            r["val_pruned_not_finetuned"] = val_metrics(f"student:{zs}")
        out["models"][name] = r
        print({k: v for k, v in r.items() if k != "latency"}, flush=True)
        del net; torch.cuda.empty_cache()

    base = json.loads((RESULTS / "eval" / "summary.json").read_text())
    out["baseline_average_val_psnr"] = base["average__vimeo_val"]["psnr"]
    (RESULTS / "efficiency.json").write_text(json.dumps(out, indent=2))

    # ---- markdown table
    t = out["models"]["RIFE teacher"]
    L = ["| Model | Params (M) | GFLOPs @448×256 | val PSNR (autocast) | val PSNR (FP32) | val PSNR (pure FP16) | val LPIPS | "
         "Latency 720p FP32 (ms) | Latency 720p FP16 (ms) | Speed-up vs teacher (720p FP16) | Peak mem 720p FP16 (MB) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in out["models"].items():
        lat = r["latency"]
        L.append(f"| {n} | {r['params_M']:.2f} | {r['gflops_448x256']:.1f} | {r['val_fp16']['psnr']:.2f} | "
                 f"{r['val_fp32']['psnr']:.2f} | {r['val_psnr_pure_fp16']:.2f} | {r['val_fp16']['lpips']:.4f} | "
                 f"{lat['1280x720_fp32']['median_ms']:.1f} | "
                 f"{lat['1280x720_fp16']['median_ms']:.1f} | "
                 f"{t['latency']['1280x720_fp16']['median_ms'] / lat['1280x720_fp16']['median_ms']:.2f}× | "
                 f"{r['peak_mem_MB_720p_fp16']:.0f} |")
    L += ["", "Batched FP16 throughput (frames per second; offline processing):", "",
          "| Model | GFLOPs | 720p, batch 8 (fps) | 448×256, batch 32 (fps) | speed-up vs teacher (720p b8) |", "|---|---|---|---|---|"]
    for n, r in out["models"].items():
        tp = r["throughput_fps"]
        L.append(f"| {n} | {r['gflops_448x256']:.2f} | {tp['1280x720_b8']:.0f} | {tp['448x256_b32']:.0f} | "
                 f"{tp['1280x720_b8'] / t['throughput_fps']['1280x720_b8']:.2f}× |")
    L += ["", "CPU latency (FP32, median ms, batch 1) and uncertainty calibration (Spearman ρ, per-frame b vs error, val):", "",
          "| Model | CPU 448×256 (ms) | CPU 1280×720 (ms) | uncertainty ρ |", "|---|---|---|---|"]
    for n, r in out["models"].items():
        rho = r.get("uncertainty_spearman_val")
        L.append(f"| {n} | {r['latency']['448x256_cpu_fp32']['median_ms']:.0f} | "
                 f"{r['latency']['1280x720_cpu_fp32']['median_ms']:.0f} | {'–' if rho is None else f'{rho:.3f}'} |")
    pr = out["prune_finetune"]
    L += ["", "Magnitude pruning of the w1.0 student (val PSNR, FP16 autocast):", "",
          "| Pruned | Conv sparsity | No fine-tune | + 3 min fine-tune | Fine-tune steps |", "|---|---|---|---|---|"]
    for k, v in pr.items():
        L.append(f"| {int(v['amount'] * 100)}% | {v['conv_sparsity']:.2f} | {v['val_no_finetune']['psnr']:.2f} | "
                 f"{v['val_finetuned']['psnr']:.2f} | {v['finetune_steps']} |")
    L += ["", "Latency at every resolution (median ms, batch 1; p90 in efficiency.json):", "",
          "| Model | " + " | ".join(f"{r} FP32 | {r} FP16" for r in RES) + " |", "|---|" + "---|" * (2 * len(RES))]
    for n, r in out["models"].items():
        L.append(f"| {n} | " + " | ".join(f"{r['latency'][f'{k}_fp32']['median_ms']:.1f} | "
                                         f"{r['latency'][f'{k}_fp16']['median_ms']:.1f}" for k in RES) + " |")
    L += ["", "Pruning vs fine-tuning (Vimeo val PSNR, FP16 eval):", "",
          "| Width | Pruned only (teacher weights copied) | Pruned + distilled fine-tune (5,000 it) | Recovered |", "|---|---|---|---|"]
    for n, r in out["models"].items():
        if "val_pruned_not_finetuned" in r:
            a, b = r["val_pruned_not_finetuned"]["psnr"], r["val_fp16"]["psnr"]
            L.append(f"| {n} | {a:.2f} | {b:.2f} | {b - a:+.2f} dB |")
    (RESULTS / "efficiency.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))

    # ---- Pareto plots: drawn by scripts/plot_pareto.py from efficiency.json (also runnable on its own, no GPU)
    import runpy
    runpy.run_path(str(ROOT / "scripts" / "plot_pareto.py"), run_name="__main__")

if __name__ == "__main__":
    main()
