"""Training losses.

charbonnier  sqrt((x - y)^2 + eps^2): behaves like L1 for large errors but is smooth at 0. Standard in VFI.
l1           plain mean absolute error (ablation 1 baseline).
census       compares the LOCAL PATTERN around each pixel (is each neighbour brighter or darker than the centre?)
             instead of raw colours. It is robust to brightness changes and sharpens edges (used by IFRNet/UnFlow).
distill      Charbonnier between student output and the frozen teacher's output (knowledge distillation). The
             teacher's output is smoother and "easier" to imitate than the ground truth, which helps a short schedule.
laplace_nll  negative log-likelihood of a Laplace distribution: |gt - pred| / b + log b, per pixel.
             Minimised when b equals the expected absolute error, so b becomes a per-pixel error PREDICTION.
             pred is DETACHED here, so this loss only trains the uncertainty output and cannot pull the image towards
             a worse solution (the model cannot "cheat" by changing pred to make b look good).
"""
import torch
import torch.nn.functional as F


def charbonnier(x, y, eps=1e-3):
    return torch.sqrt((x.float() - y.float()) ** 2 + eps * eps).mean()


def l1(x, y):
    return (x.float() - y.float()).abs().mean()


def _census_transform(img, patch=7):
    gray = (0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]) * 255.0
    k = patch * patch
    w = torch.eye(k, device=img.device, dtype=img.dtype).view(k, 1, patch, patch)
    neigh = F.conv2d(gray, w, padding=patch // 2)
    diff = neigh - gray
    return diff / torch.sqrt(0.81 + diff ** 2)          # soft sign in [-1, 1]


def census(x, y, patch=7):
    tx, ty = _census_transform(x.float(), patch), _census_transform(y.float(), patch)
    d = (tx - ty) ** 2
    d = (d / (0.1 + d)).sum(1, keepdim=True)            # robust Hamming-like distance
    # ignore a border of patch//2 where the transform sees padding
    p = patch // 2
    return d[..., p:-p, p:-p].mean() / (patch * patch)


def laplace_nll(pred, gt, log_b):
    err = (gt.float() - pred.detach().float()).abs().mean(1, keepdim=True)   # mean over RGB
    return (err * torch.exp(-log_b) + log_b).mean()


def flow_distill(student_flows, teacher_flow):
    """Charbonnier between EVERY student block's flow and the teacher's final flow (in pixels).

    Why it is needed (found in our first runs): from scratch, with only image losses and 1,500 iterations, the
    student collapsed to zero flow and a 50/50 mask, i.e. plain frame averaging (0.25 px mean flow against 7.15 px
    for the teacher, and the same PSNR as averaging). Image losses tell the model what the frame should look like,
    not WHERE things moved. The teacher's flow gives the flow branch direct supervision. This is the
    "privileged distillation" idea from the RIFE paper.
    """
    return sum(charbonnier(f, teacher_flow) for f in student_flows) / len(student_flows)


def total_loss(out, gt, cfg_loss, teacher=None):
    """Returns (scalar loss, dict of components for logging). cfg_loss = config['loss'].
    teacher = output dict of the frozen teacher on the same input (or None)."""
    pred = out["pred"]
    parts = {}
    parts["recon"] = charbonnier(pred, gt) if cfg_loss["recon"] == "charbonnier" else l1(pred, gt)
    if cfg_loss.get("census", 0):
        parts["census"] = cfg_loss["census"] * census(pred, gt)
    if cfg_loss.get("distill", 0) and teacher is not None:
        parts["distill"] = cfg_loss["distill"] * charbonnier(pred, teacher["pred"])
    if cfg_loss.get("distill_flow", 0) and teacher is not None:
        parts["distill_flow"] = cfg_loss["distill_flow"] * flow_distill(out["flows"], teacher["flow"])
    if cfg_loss.get("laplace_nll", 0):
        parts["nll"] = cfg_loss["laplace_nll"] * laplace_nll(pred, gt, out["log_b"])
    loss = sum(parts.values())
    return loss, {k: float(v.detach()) for k, v in parts.items()}
