"""Student VFI model: a small RIFE-style (IFNet) coarse-to-fine flow network + refinement + uncertainty head.

Design (re-implemented from the ideas in RIFE, Huang et al. ECCV 2022, MIT-licensed code; cited in README):
  1. A tiny shared encoder gives each input frame 4 feature channels.
  2. Three IFBlocks run at 1/4, 1/2 and full resolution. Each looks at the two frames already warped with the
     current flow estimate and predicts a CORRECTION to the two intermediate flows (F_t->0, F_t->1), a fusion
     mask, and 8 hidden feature channels passed to the next block. This is coarse-to-fine: big motions are found
     cheaply at low resolution and then refined.
  3. Blend: merged = m * warp(I0, F_t->0) + (1 - m) * warp(I1, F_t->1).
  4. A small refinement head (new, not in RIFE v4) looks at the inputs, the warped frames, the mask and the flow and
     outputs (a) an RGB residual that fixes blending artefacts and (b) log b, the per-pixel scale of a Laplace
     distribution = our UNCERTAINTY. Large b means "I expect a large error here".

Differences from the teacher: 3 blocks instead of 5, narrower blocks (width multiplier), no timestep input
(we only generate t = 0.5), plus the refinement/uncertainty head. About 2M parameters at width 1.0.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .warp import warp


def conv(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p), nn.LeakyReLU(0.2, True))


class ResConv(nn.Module):
    """Residual conv with a learnable per-channel scale (beta), as in RIFE: x + beta * conv(x)."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1))
        self.act = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.act(self.conv(x) * self.beta + x)


class Encoder(nn.Module):
    """Per-frame features (4 channels, full resolution)."""

    def __init__(self, c=16):
        super().__init__()
        self.net = nn.Sequential(conv(3, c, 3, 2, 1), conv(c, c), nn.ConvTranspose2d(c, 4, 4, 2, 1))

    def forward(self, x):
        return self.net(x)


class IFBlock(nn.Module):
    """Works internally at 1/(4*scale) resolution; outputs flow(4) + mask(1) + feat(8) at input resolution."""

    def __init__(self, cin, c, n_res=6):
        super().__init__()
        self.down = nn.Sequential(conv(cin, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.body = nn.Sequential(*[ResConv(c) for _ in range(n_res)])
        self.up = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1):
        if scale != 1:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            f = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale if scale != 1 else flow
            x = torch.cat((x, f), 1)
        out = self.up(self.body(self.down(x)))
        if scale != 1:
            out = F.interpolate(out, scale_factor=scale, mode="bilinear", align_corners=False)
        return out[:, :4] * scale, out[:, 4:5], out[:, 5:]


class RefineHead(nn.Module):
    """Inputs: I0, I1, warped0, warped1 (12) + mask (1) + flow (4) = 17 ch. Outputs: RGB residual (3) + log b (1)."""

    def __init__(self, c):
        super().__init__()
        self.down = conv(17, c, 3, 2, 1)
        self.body = nn.Sequential(ResConv(c), ResConv(c), ResConv(c))
        self.up = nn.ConvTranspose2d(c, 4, 4, 2, 1)

    def forward(self, x):
        return self.up(self.body(self.down(x)))


class StudentVFI(nn.Module):
    PAD = 32          # 1/4-scale block downsamples 4x more -> H, W must be divisible by 16; 32 is safe

    def __init__(self, width: float = 1.0, uncertainty: bool = True):
        super().__init__()
        ch = [max(16, int(round(c * width / 8)) * 8) for c in (128, 96, 64, 48)]
        self.scales = (4, 2, 1)
        self.encode = Encoder()
        self.block0 = IFBlock(6 + 8, ch[0])                  # I0, I1, f0, f1
        self.block1 = IFBlock(6 + 8 + 1 + 8 + 4, ch[1])      # warped imgs, warped feats, mask, hidden feat, (+flow)
        self.block2 = IFBlock(6 + 8 + 1 + 8 + 4, ch[2])
        self.refine = RefineHead(ch[3])
        self.uncertainty = uncertainty
        self.width = width

    def forward(self, img0, img1):
        h, w = img0.shape[-2:]
        ph, pw = (-h) % self.PAD, (-w) % self.PAD
        if ph or pw:
            img0 = F.pad(img0, (0, pw, 0, ph), mode="replicate")
            img1 = F.pad(img1, (0, pw, 0, ph), mode="replicate")
        f0, f1 = self.encode(img0), self.encode(img1)
        flow, mask, feat = self.block0(torch.cat((img0, img1, f0, f1), 1), None, scale=self.scales[0])
        flows = [flow]
        for blk, s in ((self.block1, self.scales[1]), (self.block2, self.scales[2])):
            w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
            wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
            d_flow, mask, feat = blk(torch.cat((w0, w1, wf0, wf1, mask, feat), 1), flow, scale=s)
            flow = flow + d_flow
            flows.append(flow)
        w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        merged = m * w0 + (1 - m) * w1
        r = self.refine(torch.cat((img0, img1, w0, w1, m, flow), 1))
        pred = (merged + r[:, :3]).clamp(0, 1)
        log_b = r[:, 3:4].float().clamp(-10, 3)            # Laplace log-scale, clamped for numerical stability
        out = {"pred": pred, "merged": merged, "flow": flow, "flows": flows, "mask": m,
               "warped0": w0, "warped1": w1, "log_b": log_b}
        crop = lambda t: t[..., :h, :w]
        return {k: ([crop(f) for f in v] if isinstance(v, list) else crop(v)) for k, v in out.items()}


def load_student(ckpt_path, device="cuda") -> StudentVFI:
    state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = state["extra"]["cfg"]["model"]
    m = StudentVFI(width=cfg["width"], uncertainty=cfg.get("uncertainty", True))
    m.load_state_dict(state["model"])
    return m.to(device).eval()
