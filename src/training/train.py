#!/usr/bin/env python3
"""Entry point for MAMA-SYNTH GAN training.

Run from the project root with PYTHONPATH=src:

    # Basic run
    PYTHONPATH=src python -m training.train data.data_dir=/path/to/preprocessed

    # Override model and training params
    PYTHONPATH=src python -m training.train data.data_dir=/path/to/data \\
        model.image_size=512 train.batch_size=8 train.n_epochs=100

    # Resume from checkpoint
    PYTHONPATH=src python -m training.train data.data_dir=/path/to/data \\
        train.resume_checkpoint=checkpoints/mama_synth/latest.pt

    # Ablation — disable mask conditioning
    PYTHONPATH=src python -m training.train data.data_dir=/path/to/data \\
        model.use_mask_conditioning=false experiment_name=ablation_no_mask

Checkpoints are written to:
    <checkpoint_dir>/<experiment_name>/epoch_XXXX.pt
    <checkpoint_dir>/<experiment_name>/generator_latest.pt   ← inference-ready weights
    <checkpoint_dir>/<experiment_name>/config.yaml           ← OmegaConf config snapshot
"""
from __future__ import annotations

import logging
import random
import sys

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from training.config import register_config
from training.trainer import GANTrainer

register_config()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
    force=True,
)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    _seed(cfg.data.seed)
    logging.getLogger(__name__).info("Config:\n%s", cfg)
    GANTrainer(cfg).train()


if __name__ == "__main__":
    main()
