"""Sanity test for the RIFE teacher on a synthetic translation (known ground truth).
I0 = texture, I1 = texture shifted 8 px right, GT = shifted 4 px. RIFE should be far better than averaging.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch, torch.nn.functional as F
from src.models.teacher import RIFETeacher
from src.utils import count_params, cuda_timer

dev = torch.device("cuda")
torch.manual_seed(0)
tex = F.avg_pool2d(torch.rand(1, 3, 300, 500), 9, 1, 4)           # smooth random texture
tex = (tex - tex.min()) / (tex.max() - tex.min())
crop = lambda dx: tex[..., 20:276, 40 - dx:488 - dx]                # 256x448 window, content moves +dx
i0, gt, i1 = crop(0).to(dev), crop(4).to(dev), crop(8).to(dev)
t = RIFETeacher().to(dev)
print("params:", count_params(t), "unexpected keys:", len(t.unexpected_keys), t.unexpected_keys[:3])
out = t(i0, i1)
psnr = lambda a, b: (10 * torch.log10(1 / F.mse_loss(a[..., 8:-8, 16:-16], b[..., 8:-8, 16:-16]))).item()
print(f"PSNR teacher {psnr(out['pred'], gt):.2f} dB | average {psnr((i0 + i1) / 2, gt):.2f} | duplicate {psnr(i0, gt):.2f}")
print("mean flow t->0 x:", out["flow"][:, 0, 16:-16, 16:-16].mean().item(), "(expect about +4 or -4 px)")
x0 = torch.rand(1, 3, 720, 1280, device=dev); x1 = torch.rand_like(x0)
for dt in [torch.float32, torch.float16]:
    times = []
    with torch.autocast("cuda", dtype=dt, enabled=dt != torch.float32):
        for k in range(30):
            if k < 10: t(x0, x1); continue
            with cuda_timer(times): t(x0, x1)
    print(f"720p {dt}: median {sorted(times)[len(times)//2]:.1f} ms")
