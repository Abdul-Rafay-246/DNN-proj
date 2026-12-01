"""Student VFI model = a structurally PRUNED RIFE that inherits the teacher's weights, + a new refinement /
uncertainty head. Trained with distillation.

Why not train from scratch (what we tried first, see NOTES_FOR_VIVA.md "Student collapse"):
  our from-scratch student (2.1M params) collapsed to zero flow + a 50/50 blend, i.e. plain frame averaging.
  Learning to FIND correspondences between frames takes far longer than our budget allows (RIFE trains ~300 epochs
  on 8 GPUs). A 5x higher learning rate or a 10x stronger flow-distillation loss did not change that within 400 steps.

What the student is:
  * the teacher's 5 IFBlocks run at scales 16, 8, 4, 2, 1. The student keeps 3 of them, the ones at scales 16, 4
    and 1 (teacher blocks 0, 2, 4), each at the scale it was trained for, plus the teacher's feature encoder;
  * width multiplier w: each kept block keeps only round(w * C) of its C channels. Which channels survive is decided
    by an importance score: sum over the block's residual convs of |beta_k| * L1-norm of filter k (filters with small
    weights contribute little). This is STRUCTURED pruning: whole channels are removed, so the model is really
    smaller and faster (unlike unstructured pruning, which only zeroes weights);
  * a new RefineHead (not in RIFE v4) predicts an RGB residual and log b, the per-pixel Laplace uncertainty. Its last
    layer starts at ZERO, so at step 0 the student outputs exactly the inherited blend and log b = 0.
Then it is fine-tuned with ground-truth losses + output and flow distillation from the full teacher.

Licence: RIFE / Practical-RIFE code and weights are MIT (hzwer); cited in README.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .teacher import DEFAULT_WEIGHTS, Head, IFBlock, ResConv
from .warp import warp

TEACHER_BLOCKS = (0, 2, 4)                 # which teacher blocks the student keeps
TEACHER_WIDTH = {0: 192, 1: 128, 2: 96, 3: 64, 4: 32}
SCALES = (16, 4, 1)                        # the scale each kept block was trained at


def conv(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p), nn.LeakyReLU(0.2, True))


class RefineHead(nn.Module):
    """Inputs: I0, I1, warped0, warped1 (12) + mask (1) + flow (4) = 17 ch. Outputs: RGB residual (3) + log b (1)."""

    def __init__(self, c=32):
        super().__init__()
        self.down = conv(17, c, 3, 2, 1)
        self.body = nn.Sequential(ResConv(c), ResConv(c), ResConv(c))
        self.up = nn.ConvTranspose2d(c, 4, 4, 2, 1)
        nn.init.zeros_(self.up.weight)     # start as "no correction, b = 1"
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(self.body(self.down(x)))


class SlimRefineHead(nn.Module):
    """Efficiency variant (added after the efficiency study, see RESULTS.md): the full head cost 1.98 GFLOPs at
    448x256, MORE than the two flow blocks we pruned away. This one works at 1/4 resolution with 16 channels and
    2 residual blocks (~0.3 GFLOPs). Same inputs/outputs; the correction and the uncertainty map become coarser."""

    def __init__(self, c=16):
        super().__init__()
        self.down = nn.Sequential(conv(17, c, 3, 2, 1), conv(c, c, 3, 2, 1))
        self.body = nn.Sequential(ResConv(c), ResConv(c))
        self.up = nn.ConvTranspose2d(c, 4, 8, 4, 2)                    # x4 upsampling back to full resolution
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(self.body(self.down(x)))


def block_width(i: int, width: float) -> int:
    c = TEACHER_WIDTH[TEACHER_BLOCKS[i]]
    return max(16, int(round(c * width / 8)) * 8)


class StudentVFI(nn.Module):
    PAD = 64                               # the 1/16-scale block downsamples 4x more -> H, W divisible by 64

    def __init__(self, width: float = 1.0, uncertainty: bool = True, head: str = "full"):
        super().__init__()
        self.width, self.uncertainty, self.head = width, uncertainty, head
        self.encode = Head()
        self.block0 = IFBlock(7 + 8, block_width(0, width))          # I0, I1, f0, f1, timestep
        self.block1 = IFBlock(8 + 4 + 8 + 8, block_width(1, width))  # warped I0/I1 + feats, t, mask, feat (+flow)
        self.block2 = IFBlock(8 + 4 + 8 + 8, block_width(2, width))
        self.refine = RefineHead(32) if head == "full" else SlimRefineHead(16)

    def forward(self, img0, img1):
        h, w = img0.shape[-2:]
        ph, pw = (-h) % self.PAD, (-w) % self.PAD
        if ph or pw:
            img0 = F.pad(img0, (0, pw, 0, ph), mode="replicate")
            img1 = F.pad(img1, (0, pw, 0, ph), mode="replicate")
        t = img0[:, :1] * 0 + 0.5                                     # timestep channel (always the middle)
        f0, f1 = self.encode(img0), self.encode(img1)
        flow, mask, feat = self.block0(torch.cat((img0, img1, f0, f1, t), 1), None, scale=SCALES[0])
        flows = [flow]
        for blk, s in ((self.block1, SCALES[1]), (self.block2, SCALES[2])):
            w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
            wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
            d_flow, mask, feat = blk(torch.cat((w0, w1, wf0, wf1, t, mask, feat), 1), flow, scale=s)
            flow = flow + d_flow
            flows.append(flow)
        w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        merged = m * w0 + (1 - m) * w1
        r = self.refine(torch.cat((img0, img1, w0, w1, m, flow), 1))
        pred = (merged + r[:, :3]).clamp(0, 1)
        log_b = r[:, 3:4].float().clamp(-10, 3)                       # Laplace log-scale, clamped for stability
        out = {"pred": pred, "merged": merged, "flow": flow, "flows": flows, "mask": m,
               "warped0": w0, "warped1": w1, "log_b": log_b}
        crop = lambda x: x[..., :h, :w]
        return {k: ([crop(f) for f in v] if isinstance(v, list) else crop(v)) for k, v in out.items()}


# ------------------------------------------------------------------------------------------ pruning / inheritance
def _channel_importance(sd: dict, prefix: str, c: int) -> torch.Tensor:
    """Importance of each of the c channels of a teacher block: sum over its 8 ResConvs of |beta_k| * ||W_k||_1."""
    imp = torch.zeros(c)
    for j in range(8):
        w = sd[f"{prefix}convblock.{j}.conv.weight"]                  # (c, c, 3, 3)
        beta = sd[f"{prefix}convblock.{j}.beta"].view(-1).abs()
        imp += beta * w.abs().flatten(1).sum(1)
    return imp


def _prune_block(sd: dict, src: str, dst: str, keep: int) -> dict:
    """Copy teacher block `src` into a student block with `keep` channels (keep/2 in the first conv)."""
    c = sd[f"{src}convblock.0.conv.weight"].shape[0]
    S = torch.sort(torch.topk(_channel_importance(sd, src, c), keep).indices).values
    w_mid = sd[f"{src}conv0.0.0.weight"]                               # (c/2, in, 3, 3)
    S_mid = torch.sort(torch.topk(w_mid.abs().flatten(1).sum(1), keep // 2).indices).values
    out = {
        f"{dst}conv0.0.0.weight": w_mid[S_mid], f"{dst}conv0.0.0.bias": sd[f"{src}conv0.0.0.bias"][S_mid],
        f"{dst}conv0.1.0.weight": sd[f"{src}conv0.1.0.weight"][S][:, S_mid],
        f"{dst}conv0.1.0.bias": sd[f"{src}conv0.1.0.bias"][S],
        f"{dst}lastconv.0.weight": sd[f"{src}lastconv.0.weight"][S],  # ConvTranspose: (in=c, out=52, 4, 4)
        f"{dst}lastconv.0.bias": sd[f"{src}lastconv.0.bias"],
    }
    for j in range(8):
        out[f"{dst}convblock.{j}.conv.weight"] = sd[f"{src}convblock.{j}.conv.weight"][S][:, S]
        out[f"{dst}convblock.{j}.conv.bias"] = sd[f"{src}convblock.{j}.conv.bias"][S]
        out[f"{dst}convblock.{j}.beta"] = sd[f"{src}convblock.{j}.beta"][:, S]
    return out


def init_from_teacher(student: StudentVFI, weights: Path = DEFAULT_WEIGHTS) -> dict:
    """Load the teacher checkpoint, prune it to the student's widths and copy it in. Returns a small report."""
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    new = {k: v for k, v in sd.items() if k.startswith("encode.")}
    for i, tb in enumerate(TEACHER_BLOCKS):
        new.update(_prune_block(sd, f"block{tb}.", f"block{i}.", block_width(i, student.width)))
    missing, unexpected = student.load_state_dict(new, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith("refine.") for k in missing), f"not inherited: {[k for k in missing if not k.startswith('refine.')]}"
    return {"inherited_tensors": len(new), "new_tensors (refine head)": len(missing),
            "widths": [block_width(i, student.width) for i in range(3)]}


def build_student(cfg_model: dict) -> StudentVFI:
    m = StudentVFI(width=cfg_model["width"], uncertainty=cfg_model.get("uncertainty", True),
                   head=cfg_model.get("head", "full"))
    if cfg_model.get("init", "teacher") == "teacher":
        init_from_teacher(m)
    return m


def load_student(ckpt_path, device="cuda") -> StudentVFI:
    state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = state["extra"]["cfg"]["model"]
    m = StudentVFI(width=cfg["width"], uncertainty=cfg.get("uncertainty", True), head=cfg.get("head", "full"))
    m.load_state_dict(state["model"])
    return m.to(device).eval()
