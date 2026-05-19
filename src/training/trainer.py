from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import random

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.amp import GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from models import Generator, MultiScaleDiscriminator
from training.augmentation import Augmentation
from training.dataset import MamaSynthDataset
from training.losses import FeatureMatchingLoss, LSGANLoss, TumorAwareLoss, VGGPerceptualLoss

logger = logging.getLogger(__name__)


def _autocast(enabled: bool):
    if torch.cuda.is_available():
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.amp.autocast("cpu", enabled=False)


def _lr_schedule(epoch: int, n_epochs: int, n_epochs_decay: int) -> float:
    if epoch < n_epochs:
        return 1.0
    return max(0.0, 1.0 - (epoch - n_epochs) / max(n_epochs_decay, 1))


class GANTrainer:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        in_ch = 2 if cfg.model.use_mask_conditioning else 1
        self.generator = Generator(
            in_channels=in_ch,
            out_channels=1,
            ngf=cfg.model.ngf,
            n_downsampling=cfg.model.n_downsampling,
            n_residual_blocks=cfg.model.n_residual_blocks,
        ).to(self.device)

        self.discriminator = MultiScaleDiscriminator(
            in_channels=2,
            ndf=cfg.model.ndf,
            n_scales=cfg.model.n_discriminator_scales,
            n_layers=cfg.model.n_discriminator_layers,
        ).to(self.device)

        self.opt_g = Adam(
            self.generator.parameters(),
            lr=cfg.train.lr,
            betas=(cfg.train.beta1, cfg.train.beta2),
        )
        self.opt_d = Adam(
            self.discriminator.parameters(),
            lr=cfg.train.lr,
            betas=(cfg.train.beta1, cfg.train.beta2),
        )

        sched_fn = lambda e: _lr_schedule(e, cfg.train.n_epochs, cfg.train.n_epochs_decay)
        self.sched_g = LambdaLR(self.opt_g, sched_fn)
        self.sched_d = LambdaLR(self.opt_d, sched_fn)

        self.loss_pixel = TumorAwareLoss(cfg.train.lambda_l1, cfg.train.lambda_roi)
        self.loss_perceptual = VGGPerceptualLoss().to(self.device)
        self.loss_fm = FeatureMatchingLoss(cfg.train.lambda_feature_matching)
        self.loss_gan = LSGANLoss()
        use_amp = cfg.train.mixed_precision and self.device.type == "cuda"
        self.scaler = GradScaler(self.device.type, enabled=use_amp)

        self.start_epoch = 0
        self.checkpoint_dir = Path("checkpoints") / cfg.experiment_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if cfg.train.resume_checkpoint:
            self._load_checkpoint(Path(cfg.train.resume_checkpoint))

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _build_loaders(self) -> tuple[DataLoader, Optional[DataLoader]]:
        cfg = self.cfg
        ds_kw = dict(
            data_dir=Path(cfg.data.data_dir),
            image_size=cfg.model.image_size,
            use_mask_conditioning=cfg.model.use_mask_conditioning,
            subtraction_target=cfg.train.subtraction_target,
        )
        base = MamaSynthDataset(**ds_kw, augmentation=None)
        n = len(base)
        n_val = int(n * cfg.data.val_split)
        n_train = n - n_val
        indices = list(range(n))
        random.Random(cfg.data.seed).shuffle(indices)
        train_idx, val_idx = indices[:n_train], indices[n_train:]

        aug = Augmentation(cfg.train.flip_probability, cfg.train.intensity_jitter)
        train_ds = MamaSynthDataset(**ds_kw, augmentation=aug)

        pin = self.device.type == "cuda"
        kw = dict(num_workers=cfg.data.n_workers, pin_memory=pin)
        train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=cfg.train.batch_size, shuffle=True, **kw)
        val_loader = DataLoader(Subset(base, val_idx), batch_size=1, shuffle=False, **kw) if n_val > 0 else None
        return train_loader, val_loader

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        train_loader, val_loader = self._build_loaders()
        total = self.cfg.train.n_epochs + self.cfg.train.n_epochs_decay

        logger.info(
            "Training %d / Val %d | Epochs %d | Device %s",
            len(train_loader.dataset),
            len(val_loader.dataset) if val_loader else 0,
            total,
            self.device,
        )

        for epoch in range(self.start_epoch, total):
            g_loss, d_loss = self._train_epoch(train_loader)
            self.sched_g.step()
            self.sched_d.step()

            val_mse = self._validate(val_loader) if val_loader else None
            logger.info(
                "Epoch %d/%d | G=%.4f | D=%.4f | lr=%.2e%s",
                epoch + 1, total,
                g_loss, d_loss,
                self.sched_g.get_last_lr()[0],
                f" | val_mse={val_mse:.4f}" if val_mse is not None else "",
            )

            if (epoch + 1) % self.cfg.train.save_every_epochs == 0 or epoch == total - 1:
                self._save_checkpoint(epoch)

    def _train_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.generator.train()
        self.discriminator.train()
        total_g = total_d = 0.0
        cfg = self.cfg

        for batch in loader:
            inp = batch["input"].to(self.device)
            target = batch["target"].to(self.device)
            pre = batch["pre"].to(self.device)
            mask = batch["mask"].to(self.device)

            # ── Discriminator step ─────────────────────────────────────
            self.opt_d.zero_grad(set_to_none=True)
            with _autocast(cfg.train.mixed_precision):
                with torch.no_grad():
                    fake_sub = self.generator(inp)
                fake_post = pre + fake_sub if cfg.train.subtraction_target else fake_sub
                real_post = pre + target if cfg.train.subtraction_target else target
                d_loss = self.loss_gan.discriminator_loss(
                    self.discriminator(real_post, pre),
                    self.discriminator(fake_post.detach(), pre),
                )
            self.scaler.scale(d_loss).backward()
            self.scaler.step(self.opt_d)

            # ── Generator step ─────────────────────────────────────────
            self.opt_g.zero_grad(set_to_none=True)
            with _autocast(cfg.train.mixed_precision):
                fake_sub = self.generator(inp)
                fake_post = pre + fake_sub if cfg.train.subtraction_target else fake_sub
                real_post = pre + target if cfg.train.subtraction_target else target

                fake_feat = self.discriminator(fake_post, pre)
                real_feat = self.discriminator(real_post, pre)

                g_loss = (
                    self.loss_pixel(fake_sub, target, mask)
                    + self.loss_gan.generator_loss(fake_feat)
                    + self.loss_fm(fake_feat, real_feat)
                    + cfg.train.lambda_perceptual * self.loss_perceptual(fake_post, real_post)
                )
            self.scaler.scale(g_loss).backward()
            self.scaler.step(self.opt_g)
            self.scaler.update()

            total_g += g_loss.item()
            total_d += d_loss.item()

        n = len(loader)
        return total_g / n, total_d / n

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> float:
        self.generator.eval()
        total = 0.0
        for batch in loader:
            inp = batch["input"].to(self.device)
            target = batch["target"].to(self.device)
            pre = batch["pre"].to(self.device)
            fake_sub = self.generator(inp)
            fake_post = pre + fake_sub if self.cfg.train.subtraction_target else fake_sub
            real_post = pre + target if self.cfg.train.subtraction_target else target
            total += F.mse_loss(fake_post, real_post).item()
        return total / len(loader)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int) -> None:
        path = self.checkpoint_dir / f"epoch_{epoch + 1:04d}.pt"
        torch.save(
            {
                "epoch": epoch + 1,
                "generator": self.generator.state_dict(),
                "discriminator": self.discriminator.state_dict(),
                "opt_g": self.opt_g.state_dict(),
                "opt_d": self.opt_d.state_dict(),
            },
            path,
        )
        torch.save(self.generator.state_dict(), self.checkpoint_dir / "generator_latest.pt")
        OmegaConf.save(self.cfg, self.checkpoint_dir / "config.yaml")

        latest = self.checkpoint_dir / "latest.pt"
        latest.unlink(missing_ok=True)
        latest.symlink_to(path.name)
        logger.info("Checkpoint → %s", path)

    def _load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(ckpt["generator"])
        self.discriminator.load_state_dict(ckpt["discriminator"])
        self.opt_g.load_state_dict(ckpt["opt_g"])
        self.opt_d.load_state_dict(ckpt["opt_d"])
        self.start_epoch = ckpt["epoch"]
        logger.info("Resumed from %s (epoch %d)", path, self.start_epoch)
