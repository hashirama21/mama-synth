#!/usr/bin/env python3
"""MAMA-SYNTH — Improved Submission Inference.

Grand Challenge I/O contract
-----------------------------
Input  : /input/images/pre-contrast-dce-mri-slice-breast/<uuid>.mha
          2-D float32 .mha, z-score-normalised with MAMA-SYNTH pre-contrast stats.
Output : /output/images/synthetic-contrast-dce-mri-slice-breast/output.mha
          2-D float32 .mha in the same z-score space.

Inference pipeline
------------------
1. Load pre-contrast .mha → float32 numpy array (z-score).
2. Resize to training image_size (bilinear).
3. Build 2-channel tensor [pre, zero_mask] (mask unavailable at GC inference time).
4. Run generator → subtraction prediction.
5. Reconstruct: post_synthetic = pre + subtraction.
6. Optional TTA: average with horizontally-flipped prediction.
7. Resize output back to original spatial dimensions.
8. Save as .mha preserving SITK metadata.

Environment overrides
---------------------
    MAMA_INPUT_DIR        default: /input
    MAMA_OUTPUT_DIR       default: /output
    MAMA_INPUT_SLUG       default: pre-contrast-dce-mri-slice-breast
    MAMA_PREDICTION_SLUG  default: synthetic-contrast-dce-mri-slice-breast
    MAMA_MODELS_DIR       default: /opt/app/models
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from models.generator import Generator

INPUT_DIR = Path(os.environ.get("MAMA_INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("MAMA_OUTPUT_DIR", "/output"))
INPUT_SLUG = os.environ.get("MAMA_INPUT_SLUG", "pre-contrast-dce-mri-slice-breast")
OUTPUT_SLUG = os.environ.get("MAMA_PREDICTION_SLUG", "synthetic-contrast-dce-mri-slice-breast")
MODELS_DIR = Path(os.environ.get("MAMA_MODELS_DIR", "/opt/app/models"))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_model(models_dir: Path, device: torch.device) -> tuple[Generator, DictConfig]:
    cfg: DictConfig = OmegaConf.load(models_dir / "config.yaml")
    in_ch = 2 if cfg.model.use_mask_conditioning else 1
    model = Generator(
        in_channels=in_ch,
        out_channels=1,
        ngf=cfg.model.ngf,
        n_downsampling=cfg.model.n_downsampling,
        n_residual_blocks=cfg.model.n_residual_blocks,
    )
    state = torch.load(models_dir / "generator.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval().to(device)
    return model, cfg


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def _load_input(slug: str) -> tuple[np.ndarray, sitk.Image]:
    search_dir = INPUT_DIR / "images" / slug
    candidates = sorted(search_dir.glob("*.mha")) + sorted(search_dir.glob("*.nii.gz"))
    if not candidates:
        raise FileNotFoundError(
            f"No input image found in {search_dir}.\n"
            f"Contents of /input/images: {list((INPUT_DIR / 'images').rglob('*'))}"
        )
    sitk_img = sitk.ReadImage(str(candidates[0]))
    arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr, sitk_img


def _save_output(arr: np.ndarray, reference: sitk.Image, slug: str) -> None:
    out_img = sitk.GetImageFromArray(arr.astype(np.float32))
    out_img.CopyInformation(reference)
    out_dir = OUTPUT_DIR / "images" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out_img, str(out_dir / "output.mha"))


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _to_tensor(arr: np.ndarray, size: int, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    if arr.shape != (size, size):
        t = F.interpolate(t, (size, size), mode="bilinear", align_corners=False)
    return t.squeeze(0)  # (1, H, W)


def _predict(
    model: Generator,
    pre: torch.Tensor,
    cfg: DictConfig,
) -> torch.Tensor:
    mask = torch.zeros_like(pre)
    inp = torch.cat([pre, mask], dim=0) if cfg.model.use_mask_conditioning else pre
    with torch.no_grad():
        sub = model(inp.unsqueeze(0)).squeeze(0)
    return pre + sub if cfg.train.subtraction_target else sub


def _predict_with_tta(
    model: Generator,
    pre: torch.Tensor,
    cfg: DictConfig,
) -> torch.Tensor:
    pred = _predict(model, pre, cfg)
    pre_flip = torch.flip(pre, dims=[-1])
    pred_flip = torch.flip(_predict(model, pre_flip, cfg), dims=[-1])
    return (pred + pred_flip) * 0.5


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> int:
    sep = "=" * 60
    print(sep)
    print("  MAMA-SYNTH Improved Submission")
    print(sep)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device     : {device}")

    model, cfg = _load_model(MODELS_DIR, device)
    print(f"  Experiment : {cfg.experiment_name} | size={cfg.model.image_size}")
    print(f"  Sub-target : {cfg.train.subtraction_target} | TTA={cfg.use_tta}")

    pre_arr, sitk_img = _load_input(INPUT_SLUG)
    orig_h, orig_w = pre_arr.shape
    print(f"  Input shape: {pre_arr.shape}  z-range=[{pre_arr.min():.2f}, {pre_arr.max():.2f}]")

    pre_t = _to_tensor(pre_arr, cfg.model.image_size, device)

    infer_fn = _predict_with_tta if cfg.use_tta else _predict
    post_t = infer_fn(model, pre_t, cfg)

    post_arr = post_t.squeeze().cpu().numpy()
    if post_arr.shape != (orig_h, orig_w):
        t = torch.from_numpy(post_arr).unsqueeze(0).unsqueeze(0)
        post_arr = F.interpolate(t, (orig_h, orig_w), mode="bilinear", align_corners=False).squeeze().numpy()

    print(f"  Output z-range: [{post_arr.min():.2f}, {post_arr.max():.2f}]")
    _save_output(post_arr, sitk_img, OUTPUT_SLUG)
    print(f"  Saved → {OUTPUT_DIR / 'images' / OUTPUT_SLUG / 'output.mha'}")
    print(sep)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())