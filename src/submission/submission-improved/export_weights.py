#!/usr/bin/env python3
"""Extract generator weights from a training checkpoint for Docker submission.

Usage:
    python export_weights.py \
        --checkpoint checkpoints/mama_synth/latest.pt \
        --config    checkpoints/mama_synth/config.yaml \
        --output    src/submission/submission-improved/models/
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--config", required=True, help="Path to config.yaml (OmegaConf)")
    parser.add_argument("--output", default="models/", help="Output directory for inference artefacts")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    generator_state = ckpt.get("generator", ckpt)
    torch.save(generator_state, out_dir / "generator.pt")
    print(f"Generator weights → {out_dir / 'generator.pt'}")

    shutil.copy(args.config, out_dir / "config.yaml")
    print(f"Config            → {out_dir / 'config.yaml'}")


if __name__ == "__main__":
    main()
