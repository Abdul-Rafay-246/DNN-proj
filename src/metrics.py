"""Image-quality metrics, computed PER IMAGE (so we can do per-frame analysis, binning and failure mining).

PSNR  = 10 log10(1 / MSE) on [0,1] RGB. Higher is better; +1 dB is a clearly visible improvement.
SSIM  = structural similarity, Gaussian window 11x11, sigma 1.5 (Wang et al. 2004), averaged over RGB.
LPIPS = learned perceptual distance (AlexNet features), lower is better. It is closer to human judgement
        of blur/ghosting than PSNR is.
"""
import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    mse = (pred.float() - gt.float()).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def _gauss_window(size=11, sigma=1.5, device="cpu"):
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    pred, gt = pred.float(), gt.float()
    w = _gauss_window(device=pred.device)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.conv2d(pred, w, groups=3)
    mu_y = F.conv2d(gt, w, groups=3)
    sxx = F.conv2d(pred * pred, w, groups=3) - mu_x ** 2
    syy = F.conv2d(gt * gt, w, groups=3) - mu_y ** 2
    sxy = F.conv2d(pred * gt, w, groups=3) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(1)


_lpips_net = None


def lpips(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    global _lpips_net
    if _lpips_net is None:
        import lpips as lp
        _lpips_net = lp.LPIPS(net="alex", verbose=False).to(pred.device).eval().requires_grad_(False)
    with torch.no_grad():
        return _lpips_net(pred.float() * 2 - 1, gt.float() * 2 - 1).flatten()


def all_metrics(pred, gt, with_lpips=True) -> dict:
    out = {"psnr": psnr(pred, gt), "ssim": ssim(pred, gt)}
    if with_lpips:
        out["lpips"] = lpips(pred, gt)
    return {k: v.cpu() for k, v in out.items()}
