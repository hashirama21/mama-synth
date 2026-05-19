"""ResNet-based generator — Pix2PixHD global architecture with Instance Normalisation.

Design:
  - Mask conditioning via an extra input channel (pre + mask = 2 channels).
  - Linear output (no activation) so the model predicts directly in z-score space.
  - Subtraction target at training time: model predicts (post_z − pre_z); at
    inference, post_z_synthetic = pre_z + model_output.
  - Instance Norm throughout (never Batch Norm) for cross-domain robustness.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _ConvINReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1) -> None:
        super().__init__()
        pad = (kernel - 1) // 2
        self.block = nn.Sequential(
            nn.ReflectionPad2d(pad),
            nn.Conv2d(in_ch, out_ch, kernel, stride, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _UpsampleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, out_ch, 3, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Generator(nn.Module):
    """Fully-convolutional generator; handles any spatial size at inference."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        ngf: int = 64,
        n_downsampling: int = 4,
        n_residual_blocks: int = 9,
    ) -> None:
        super().__init__()

        encoder: list[nn.Module] = [_ConvINReLU(in_channels, ngf, 7)]
        ch = ngf
        for _ in range(n_downsampling):
            encoder.append(_ConvINReLU(ch, ch * 2, 3, stride=2))
            ch *= 2

        residual = [_ResidualBlock(ch) for _ in range(n_residual_blocks)]

        decoder: list[nn.Module] = []
        for _ in range(n_downsampling):
            decoder.append(_UpsampleBlock(ch, ch // 2))
            ch //= 2
        decoder += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ch, out_channels, 7),
        ]

        self.encoder = nn.Sequential(*encoder)
        self.residual = nn.Sequential(*residual)
        self.decoder = nn.Sequential(*decoder)
        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.residual(self.encoder(x)))

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm2d) and m.affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
