"""U-Net regression adaptation: same-padding convolutions and linear output.

Encoder/decoder and skip concatenations follow Ronneberger et al. (2015).
GroupNorm supports batch-one crops; this is not a RadioUNet reproduction.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs), nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs), nn.ReLU(inplace=True),
        )


class ReconstructionUNet(nn.Module):
    def __init__(self, channels: int, width: int = 32) -> None:
        super().__init__()
        if width < 8 or width % 8:
            raise ValueError("U-Net width must be a positive multiple of eight")
        widths = [width * 2 ** level for level in range(5)]
        self.encoder = nn.ModuleList([
            DoubleConv(channels if level == 0 else widths[level - 1], size)
            for level, size in enumerate(widths)
        ])
        self.up = nn.ModuleList([
            nn.ConvTranspose2d(widths[level], widths[level - 1], 2, stride=2)
            for level in range(4, 0, -1)
        ])
        self.decoder = nn.ModuleList([
            DoubleConv(2 * widths[level - 1], widths[level - 1])
            for level in range(4, 0, -1)
        ])
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        height, width = inputs.shape[-2:]
        value = F.pad(inputs, (0, (-width) % 16, 0, (-height) % 16))
        skips = []
        for level, block in enumerate(self.encoder):
            if level:
                value = F.max_pool2d(value, 2)
            value = block(value)
            skips.append(value)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips[:-1])):
            value = block(torch.cat((up(value), skip), dim=1))
        return self.head(value)[..., :height, :width]
