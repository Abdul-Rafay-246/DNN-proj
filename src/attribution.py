"""Grad-CAM for the QC classifier, independent of dataset/training entry points."""
import torch
import torch.nn.functional as F


def gradcam(model, x, cls):
    features = {}
    hook = model.features[-1].register_forward_hook(lambda m, i, o: features.__setitem__("a", o))
    try:
        with torch.enable_grad():
            inputs = x.detach()[None].requires_grad_(True)
            score = model(inputs)[0, cls]
            activation = features["a"]
            gradients = torch.autograd.grad(score, activation)[0]
            cam = F.relu((gradients.mean((2, 3), keepdim=True) * activation).sum(1))[0]
            cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
    finally:
        hook.remove()
