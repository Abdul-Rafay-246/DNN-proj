"""Environment check for the VFI project (section 1 of the plan).

Runs a REAL CUDA operation (conv forward + backward, fp32 and AMP) instead of
just calling torch.cuda.is_available(), because on RTX 50-series (sm_120) an
old PyTorch build reports CUDA as available but then fails with
"no kernel image is available for execution on the device".

Writes the results to results/environment.md and prints them.
"""
import platform
import shutil
import sys
import time
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]


def cuda_smoke_test(device: torch.device) -> dict:
    """Conv forward+backward in fp32 and in autocast; returns timings and peak VRAM."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(6, 64, 3, padding=1), torch.nn.PReLU(64),
        torch.nn.Conv2d(64, 3, 3, padding=1),
    ).to(device)
    x = torch.randn(8, 6, 256, 256, device=device, requires_grad=True)
    out = {}
    for name, dtype in [("fp32", None), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        # Warm-up: the first calls include cuDNN autotuning (benchmark=True) and
        # CUDA context/kernel loading, which would inflate the timing.
        for _ in range(5):
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                net(x).float().abs().mean().backward()
        x.grad = None
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                y = net(x)
                loss = y.float().abs().mean()
            loss.backward()
        torch.cuda.synchronize()
        out[name] = {
            "ms_per_iter": (time.perf_counter() - t0) * 100,
            "peak_mb": torch.cuda.max_memory_allocated() / 2**20,
            "loss_finite": bool(torch.isfinite(loss).item()),
            "grad_finite": bool(torch.isfinite(x.grad).all().item()),
        }
        x.grad = None
    return out


def main() -> None:
    lines = ["# Environment report", ""]
    lines.append(f"- OS: {platform.platform()}")
    lines.append(f"- Python: {sys.version.split()[0]} ({sys.executable})")
    lines.append(f"- torch: {torch.__version__}, torchvision: {torchvision.__version__}")
    lines.append(f"- torch built with CUDA: {torch.version.cuda}, cuDNN: {torch.backends.cudnn.version()}")
    ok = torch.cuda.is_available()
    lines.append(f"- torch.cuda.is_available(): {ok}")
    if ok:
        dev = torch.device("cuda:0")
        p = torch.cuda.get_device_properties(dev)
        cap = torch.cuda.get_device_capability(dev)
        archs = torch.cuda.get_arch_list()
        lines.append(f"- GPU: {p.name}")
        lines.append(f"- VRAM: {p.total_memory / 2**30:.2f} GiB, SMs: {p.multi_processor_count}")
        lines.append(f"- Compute capability: sm_{cap[0]}{cap[1]}")
        lines.append(f"- Arch list in this torch build: {', '.join(archs)}")
        lines.append(f"- sm_{cap[0]}{cap[1]} supported by build: {f'sm_{cap[0]}{cap[1]}' in archs}")
        lines.append(f"- bf16 supported: {torch.cuda.is_bf16_supported()}")
        lines.append("")
        lines.append("## Real CUDA op test (Conv2d fwd+bwd, batch 8, 6x256x256)")
        lines.append("")
        lines.append("| precision | ms/iter | peak VRAM (MB) | loss finite | grad finite |")
        lines.append("|---|---|---|---|---|")
        for k, v in cuda_smoke_test(dev).items():
            lines.append(f"| {k} | {v['ms_per_iter']:.1f} | {v['peak_mb']:.0f} | {v['loss_finite']} | {v['grad_finite']} |")
    du = shutil.disk_usage(ROOT)
    lines.append("")
    lines.append(f"- Disk free on project drive: {du.free / 2**30:.1f} GiB")
    text = "\n".join(lines) + "\n"
    report = ROOT / "results" / "environment.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
