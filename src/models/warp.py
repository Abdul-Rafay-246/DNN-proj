"""Backward warping with optical flow.

warp(img, flow) samples `img` at (x + flow_x, y + flow_y) for every output pixel.
In VFI, `flow` is the flow from the *intermediate* time t to frame 0 (or 1), so
warp(I0, F_t->0) moves frame 0's content to where it should be at time t.
Implemented with grid_sample (bilinear). Out-of-image samples copy the border pixel.
Same convention as RIFE's warplayer, so RIFE weights work with it.
"""
import torch
import torch.nn.functional as F

_grid_cache: dict = {}


def _base_grid(n, h, w, device, dtype):
    key = (h, w, device, dtype)
    if key not in _grid_cache:
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        _grid_cache[key] = torch.stack((gx, gy), dim=0).unsqueeze(0)   # 1,2,H,W in [-1,1]
    return _grid_cache[key].expand(n, -1, -1, -1)


def warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """img: N,C,H,W   flow: N,2,H,W in pixels (x, y)."""
    n, _, h, w = img.shape
    # convert pixel displacement to grid_sample's [-1,1] coordinate units
    scale = torch.tensor([2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)], device=flow.device, dtype=flow.dtype)
    grid = _base_grid(n, h, w, flow.device, flow.dtype) + flow * scale.view(1, 2, 1, 1)
    return F.grid_sample(img, grid.permute(0, 2, 3, 1).to(img.dtype), mode="bilinear",
                         padding_mode="border", align_corners=True)
