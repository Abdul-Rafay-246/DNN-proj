"""Frozen teacher: Practical-RIFE v4.26 (IFNet_HDv3).

Source: https://github.com/hzwer/Practical-RIFE (MIT licence), weights `RIFEv4.26_0921.zip`
from the author's Hugging Face repo `hzwer/RIFE`. Paper: Huang et al., "Real-Time Intermediate
Flow Estimation for Video Frame Interpolation", ECCV 2022.

What changed compared with the author's IFNet_HDv3.py: commented-out and unused code was removed,
our own `warp` is used, inference only, and the forward pass returns flows and the blend mask as well
(we need them for distillation and explainability). The layer names are unchanged so the official weights load strictly.

How RIFE works (for the viva): 5 IFBlocks run coarse-to-fine (input downscaled 16x, 8x, 4x, 2x, 1x).
Each block looks at both frames (already warped with the current flow estimate) and predicts a
*correction* to the two intermediate flows F_t->0 and F_t->1, plus a fusion mask. The final frame is
mask * warp(I0, F_t->0) + (1 - mask) * warp(I1, F_t->1).
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .warp import warp

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "data" / "raw" / "rife" / "extracted" / "RIFEv4.26_0921" / "flownet.pkl"


def conv(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, bias=True), nn.LeakyReLU(0.2, True))


class Head(nn.Module):
    """Small encoder giving 4 feature channels per frame (at full resolution)."""

    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    """Predicts (flow 4ch, mask 1ch, feature 8ch) at a given scale."""

    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = F.interpolate(self.lastconv(feat), scale_factor=scale, mode="bilinear", align_corners=False)
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class IFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()

    def forward(self, img0, img1, timestep=0.5, scale_list=(16, 8, 4, 2, 1)):
        t = img0[:, :1] * 0 + timestep
        f0, f1 = self.encode(img0), self.encode(img1)
        w0, w1 = img0, img1
        flow = mask = feat = None
        flows = []
        for i, blk in enumerate([self.block0, self.block1, self.block2, self.block3, self.block4]):
            if flow is None:
                flow, mask, feat = blk(torch.cat((img0, img1, f0, f1, t), 1), None, scale=scale_list[i])
            else:
                wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                fd, mask, feat = blk(torch.cat((w0, w1, wf0, wf1, t, mask, feat), 1), flow, scale=scale_list[i])
                flow = flow + fd
            flows.append(flow)
            w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        pred = w0 * m + w1 * (1 - m)
        return {"pred": pred, "flow": flow, "mask": m, "flows": flows, "warped0": w0, "warped1": w1}


class RIFETeacher(nn.Module):
    """Frozen wrapper. Input: two N,3,H,W tensors in [0,1], any size (padded internally to /64)."""

    PAD = 64   # block0 works at 1/16 scale and its conv0 halves twice more -> needs H, W divisible by 64

    def __init__(self, weights: Path = DEFAULT_WEIGHTS):
        super().__init__()
        self.net = IFNet()
        sd = torch.load(weights, map_location="cpu", weights_only=True)   # weights_only: never run pickled code
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        # The official checkpoint may contain training-only modules (e.g. a teacher block); those are "unexpected"
        # and harmless. Anything "missing" would mean our architecture does not match -> fail loudly.
        if missing:
            raise RuntimeError(f"RIFE weights do not match architecture, missing: {missing[:5]}")
        self.unexpected_keys = unexpected
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, img0, img1, timestep=0.5):
        h, w = img0.shape[-2:]
        ph, pw = (-h) % self.PAD, (-w) % self.PAD
        if ph or pw:
            img0 = F.pad(img0, (0, pw, 0, ph), mode="replicate")
            img1 = F.pad(img1, (0, pw, 0, ph), mode="replicate")
        out = self.net(img0, img1, timestep)
        out = {k: (v[..., :h, :w] if torch.is_tensor(v) else [f[..., :h, :w] for f in v]) for k, v in out.items()}
        out["pred"] = out["pred"].clamp(0, 1)
        return out
