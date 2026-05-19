"""Multi-scale PatchGAN discriminator with Instance Normalisation.

The discriminator receives concatenated (prediction | conditioning) pairs.
Inputs are normalised to ≈ [-1, 1] via symmetric clipping before entering the
network to stabilise training on z-score images.
"""
from __future__ import annotations

import torch
import torch.nn as nn

_CLIP_SIGMA = 5.0


def _disc_normalise(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-_CLIP_SIGMA, _CLIP_SIGMA) / _CLIP_SIGMA


class _PatchDiscriminator(nn.Module):
    """Single PatchGAN discriminator; returns features at every layer."""

    def __init__(self, in_channels: int, ndf: int = 64, n_layers: int = 3) -> None:
        super().__init__()
        seq: list[nn.Module] = [
            nn.Conv2d(in_channels, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        ch = ndf
        for i in range(1, n_layers + 1):
            out_ch = min(ch * 2, ndf * 8)
            stride = 1 if i == n_layers else 2
            seq += [
                nn.Conv2d(ch, out_ch, 4, stride=stride, padding=1, bias=False),
                nn.InstanceNorm2d(out_ch, affine=True, eps=1e-3),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = out_ch
        seq.append(nn.Conv2d(ch, 1, 4, stride=1, padding=1))
        self.layers = nn.ModuleList(seq)
        self._init_weights()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return intermediate features + final logit map."""
        features: list[torch.Tensor] = []
        out = x
        for layer in self.layers:
            out = layer(out)
            features.append(out)
        return features

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class MultiScaleDiscriminator(nn.Module):
    """Apply PatchGAN at n_scales spatial resolutions and collect all outputs."""

    def __init__(
        self,
        in_channels: int = 2,
        ndf: int = 64,
        n_scales: int = 3,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.discs = nn.ModuleList(
            [_PatchDiscriminator(in_channels, ndf, n_layers) for _ in range(n_scales)]
        )
        self.pool = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(
        self, pred: torch.Tensor, cond: torch.Tensor
    ) -> list[list[torch.Tensor]]:
        """Evaluate concatenated (pred | cond) at each spatial scale."""
        x = torch.cat([_disc_normalise(pred), _disc_normalise(cond)], dim=1)
        results: list[list[torch.Tensor]] = []
        for disc in self.discs:
            results.append(disc(x))
            x = self.pool(x)
        return results