"""Bad-frame QC classifier: MobileNetV3-Small (ImageNet-pretrained, torchvision) with a 6-channel first conv.

Why MobileNetV3-Small: 1.5M params, a few ms per frame, so QC costs almost nothing next to interpolation.
Alternative: EfficientNet-B0 (5.3M, more accurate on ImageNet, ~3x slower). For 5 synthetic classes the small one suffices.
6 channels: the pretrained first conv expects RGB. We copy its RGB filters into both halves (current frame,
|cur - prev|) and halve all of them, so at the start the layer's output has about the same scale as before.
"""
import torch
import torch.nn as nn
import torchvision

from ..qc_data import CLASSES


def build_qc(pretrained: bool = True) -> nn.Module:
    m = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
    old = m.features[0][0]
    new = nn.Conv2d(6, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    with torch.no_grad():
        new.weight.copy_(torch.cat([old.weight, old.weight], dim=1) * 0.5)
    m.features[0][0] = new
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASSES))
    return m
