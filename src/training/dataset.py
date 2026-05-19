from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from training.augmentation import Augmentation


def _load_mha(path: Path) -> np.ndarray:
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)
    return arr[0] if arr.ndim == 3 and arr.shape[0] == 1 else arr


def _resize(arr: np.ndarray, size: int) -> np.ndarray:
    if arr.shape == (size, size):
        return arr
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return F.interpolate(t, (size, size), mode="bilinear", align_corners=False).squeeze().numpy()


class MamaSynthDataset(Dataset):
    """Loads preprocessed 2-D z-score .mha slices for GAN training.

    Expected directory layout (output of preprocess.py):
        data_dir/mha/input/          ← pre-contrast slices
        data_dir/mha/ground_truth/   ← peak-enhancement slices
        data_dir/mha/mask/           ← tumour masks (optional)
    """

    def __init__(
        self,
        data_dir: Path,
        image_size: int,
        use_mask_conditioning: bool,
        subtraction_target: bool,
        augmentation: Optional[Augmentation] = None,
    ) -> None:
        data_dir = Path(data_dir)
        pre_dir = data_dir / "mha" / "input"
        gt_dir = data_dir / "mha" / "ground_truth"
        mask_dir = data_dir / "mha" / "mask"

        self.image_size = image_size
        self.use_mask_conditioning = use_mask_conditioning
        self.subtraction_target = subtraction_target
        self.augmentation = augmentation

        self.samples: list[tuple[Path, Path, Optional[Path]]] = []
        for pre_file in sorted(pre_dir.glob("*.mha")):
            gt_file = gt_dir / pre_file.name
            if not gt_file.exists():
                continue
            mask_file = mask_dir / pre_file.name
            self.samples.append((
                pre_file,
                gt_file,
                mask_file if mask_file.exists() else None,
            ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        pre_file, gt_file, mask_file = self.samples[idx]

        pre = _resize(_load_mha(pre_file), self.image_size)
        post = _resize(_load_mha(gt_file), self.image_size)
        mask: Optional[np.ndarray] = None
        if mask_file is not None:
            mask = (_resize(_load_mha(mask_file), self.image_size) > 0.5).astype(np.float32)

        target = (post - pre) if self.subtraction_target else post

        if self.augmentation is not None:
            pre, target, mask = self.augmentation(pre, target, mask)

        inp = self._build_input(pre, mask)
        mask_t = (
            torch.from_numpy(mask).unsqueeze(0)
            if mask is not None
            else torch.zeros(1, self.image_size, self.image_size)
        )

        return {
            "input": inp,
            "target": torch.from_numpy(target.copy()).unsqueeze(0),
            "pre": torch.from_numpy(pre.copy()).unsqueeze(0),
            "mask": mask_t,
            "case_id": pre_file.stem,
        }

    def _build_input(self, pre: np.ndarray, mask: Optional[np.ndarray]) -> torch.Tensor:
        pre_t = torch.from_numpy(pre.copy()).unsqueeze(0)
        if self.use_mask_conditioning:
            mask_t = torch.from_numpy(mask).unsqueeze(0) if mask is not None else torch.zeros_like(pre_t)
            return torch.cat([pre_t, mask_t], dim=0)
        return pre_t