from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class DataConfig:
    data_dir: str = MISSING
    stats_file: str = "src/preprocessing/training_pre_stats.json"
    val_split: float = 0.1
    n_workers: int = 4
    seed: int = 42


@dataclass
class ModelConfig:
    image_size: int = 512
    ngf: int = 64
    ndf: int = 64
    n_residual_blocks: int = 9
    n_downsampling: int = 4
    n_discriminator_layers: int = 3
    n_discriminator_scales: int = 3
    use_mask_conditioning: bool = True


@dataclass
class TrainConfig:
    subtraction_target: bool = True
    n_epochs: int = 200
    n_epochs_decay: int = 100
    batch_size: int = 4
    lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    lambda_l1: float = 10.0
    lambda_roi: float = 4.0
    lambda_perceptual: float = 0.5
    lambda_feature_matching: float = 10.0
    flip_probability: float = 0.5
    intensity_jitter: float = 0.05
    save_every_epochs: int = 10
    mixed_precision: bool = True
    resume_checkpoint: Optional[str] = None


@dataclass
class MamaSynthConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    experiment_name: str = "mama_synth"
    use_tta: bool = True


def register_config() -> None:
    cs = ConfigStore.instance()
    cs.store(name="base_config", node=MamaSynthConfig)
