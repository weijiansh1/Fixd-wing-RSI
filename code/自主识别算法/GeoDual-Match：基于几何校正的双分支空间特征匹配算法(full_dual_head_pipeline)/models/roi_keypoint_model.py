"""A small U-shaped heatmap network; output is five H/4 x W/4 heatmaps."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(ConvNormAct(channels, channels), ConvNormAct(channels, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ROIKeypointNet(nn.Module):
    """~1.3M parameter local keypoint model.

    Input: Bx3x256x256 (any multiple of four works).
    Output channels: apex, panel_tr, panel_br, panel_bl, panel_tl.
    """
    names = ('apex', 'panel_tr', 'panel_br', 'panel_bl', 'panel_tl')

    def __init__(self, num_keypoints: int = 5, width: int = 32) -> None:
        super().__init__()
        self.stem = ConvNormAct(3, width, 2)                 # 128
        self.enc1 = nn.Sequential(ConvNormAct(width, width * 2, 2), Residual(width * 2))  # 64
        self.enc2 = nn.Sequential(ConvNormAct(width * 2, width * 3, 2), Residual(width * 3))  # 32
        self.enc3 = nn.Sequential(ConvNormAct(width * 3, width * 4, 2), Residual(width * 4))  # 16
        self.dec2 = nn.Sequential(ConvNormAct(width * 4 + width * 3, width * 3), Residual(width * 3))
        self.dec1 = nn.Sequential(ConvNormAct(width * 3 + width * 2, width * 2), Residual(width * 2))
        self.head = nn.Sequential(ConvNormAct(width * 2, width * 2), nn.Conv2d(width * 2, num_keypoints, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x); f1 = self.enc1(x); f2 = self.enc2(f1); f3 = self.enc3(f2)
        d2 = F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat((d2, f2), dim=1))
        d1 = F.interpolate(d2, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        return self.head(self.dec1(torch.cat((d1, f1), dim=1)))


def decode_heatmaps(heatmaps: torch.Tensor) -> torch.Tensor:
    """Return sub-pixel (x,y) locations in heatmap coordinates via soft-argmax."""
    batch, channels, height, width = heatmaps.shape
    probs = torch.softmax(heatmaps.flatten(2) * 8.0, dim=-1)
    xs = torch.arange(width, device=heatmaps.device, dtype=heatmaps.dtype).repeat(height)
    ys = torch.arange(height, device=heatmaps.device, dtype=heatmaps.dtype).repeat_interleave(width)
    return torch.stack(((probs * xs).sum(-1), (probs * ys).sum(-1)), dim=-1).reshape(batch, channels, 2)
