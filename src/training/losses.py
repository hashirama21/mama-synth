from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_PERCEPTUAL_CLIP = 5.0
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class TumorAwareLoss(nn.Module):
    """Global L1 + amplified L1 inside the tumour mask."""

    def __init__(self, lambda_l1: float = 10.0, lambda_roi: float = 4.0) -> None:
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_roi = lambda_roi

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        l1 = F.l1_loss(pred, target)
        if mask is None or not mask.any():
            return self.lambda_l1 * l1
        roi_mask = mask.bool()
        roi = F.l1_loss(pred[roi_mask], target[roi_mask])
        return self.lambda_l1 * l1 + self.lambda_roi * roi


class VGGPerceptualLoss(nn.Module):
    """VGG16 feature-matching loss — frozen network, fully differentiable."""

    def __init__(self) -> None:
        super().__init__()
        self._available = False
        try:
            import torchvision.models as tvm
            vgg = tvm.vgg16(weights=tvm.VGG16_Weights.DEFAULT)
            self.features = nn.Sequential(*list(vgg.features[:16]))
            for p in self.features.parameters():
                p.requires_grad_(False)
            self._register_imagenet_stats()
            self._available = True
        except ImportError:
            pass

    def _register_imagenet_stats(self) -> None:
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def _to_rgb(self, x: torch.Tensor) -> torch.Tensor:
        norm = (x.clamp(-_PERCEPTUAL_CLIP, _PERCEPTUAL_CLIP) / _PERCEPTUAL_CLIP + 1.0) / 2.0
        rgb = norm.expand(-1, 3, -1, -1)
        return (rgb - self.mean) / self.std  # type: ignore[attr-defined]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self._available:
            return pred.new_zeros(())
        feat_pred = self.features(self._to_rgb(pred))
        feat_target = self.features(self._to_rgb(target)).detach()
        return F.l1_loss(feat_pred, feat_target)


class FeatureMatchingLoss(nn.Module):
    """L1 on intermediate discriminator features (improves training stability)."""

    def __init__(self, lambda_fm: float = 10.0) -> None:
        super().__init__()
        self.lambda_fm = lambda_fm

    def forward(
        self,
        fake_features: list[list[torch.Tensor]],
        real_features: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        loss = fake_features[0][0].new_zeros(())
        n = 0
        for fake_scale, real_scale in zip(fake_features, real_features):
            for fake_f, real_f in zip(fake_scale[:-1], real_scale[:-1]):
                loss = loss + F.l1_loss(fake_f, real_f.detach())
                n += 1
        return self.lambda_fm * loss / max(n, 1)


class LSGANLoss(nn.Module):
    """Least-squares GAN loss (Mao et al., 2017)."""

    @staticmethod
    def _apply(outputs: list[list[torch.Tensor]], label: float) -> torch.Tensor:
        loss = outputs[0][-1].new_zeros(())
        for scale in outputs:
            logits = scale[-1]
            loss = loss + F.mse_loss(logits, torch.full_like(logits, label))
        return loss / len(outputs)

    def generator_loss(self, fake_outputs: list[list[torch.Tensor]]) -> torch.Tensor:
        return self._apply(fake_outputs, 1.0)

    def discriminator_loss(
        self,
        real_outputs: list[list[torch.Tensor]],
        fake_outputs: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        return 0.5 * (self._apply(real_outputs, 1.0) + self._apply(fake_outputs, 0.0))
