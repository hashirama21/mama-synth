from __future__ import annotations

import random
from typing import Optional

import numpy as np


class Augmentation:
    """Spatially-consistent augmentation for (pre, target, mask) triplets."""

    def __init__(self, flip_probability: float = 0.5, intensity_jitter: float = 0.05) -> None:
        self.flip_probability = flip_probability
        self.intensity_jitter = intensity_jitter

    def __call__(
        self,
        pre: np.ndarray,
        target: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        if random.random() < self.flip_probability:
            pre = np.fliplr(pre).copy()
            target = np.fliplr(target).copy()
            if mask is not None:
                mask = np.fliplr(mask).copy()

        if self.intensity_jitter > 0:
            scale = 1.0 + random.uniform(-self.intensity_jitter, self.intensity_jitter)
            pre = pre * scale
            target = target * scale

        return pre, target, mask
