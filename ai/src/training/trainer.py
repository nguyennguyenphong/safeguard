"""
src/training/trainer.py
SafeGuard AI — Main Trainer

Production-grade training loop with the following features:
  - Mixed precision (AMP) training
  - Gradient accumulation
  - Gradient clipping
  - MixUp augmentation
  - EarlyStopping
  - JSON epoch logging
  - TensorBoard support
  - Detailed per-batch progress bar
"""

import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional, Tuple
from pathlib import Path

from src.training.losses import build_loss
from src.training.metrics import MetricsAccumulator, MetricResult
from src.utils.logger import get_logger, EpochLogger
from src.utils.checkpoint import CheckpointManager

logger = get_logger(__name__)


# ─── MixUp ────────────────────────────────────────────────

def mixup_data(
    rgb: torch.Tensor,
    ela: torch.Tensor,
    srm: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    MixUp augmentation: mix two samples with weight lambda.
    Helps the model learn smoother decision boundaries.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = rgb.size(0)
    index = torch.randperm(batch_size, device=rgb.device)

    mixed_rgb = lam * rgb + (1 - lam) * rgb[index]
    mixed_ela = lam * ela + (1 - lam) * ela[index]
    mixed_srm = lam * srm + (1 - lam) * srm[index]

    targets_a = targets
    targets_b = targets[index]

    return mixed_rgb, mixed_ela, mixed_srm, targets_a, targets_b, lam


def mixup_criterion(
    criterion: nn.Module,
    logits: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    return lam * criterion(logits, targets_a) + (1 - lam) * criterion(logits, targets_b)


# ─── Early Stopping ───────────────────────────────────────

class EarlyStopping:
    """Early stopping with patience by val metric."""

    def __init__(self, patience: int = 10, mode: str = "max", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_value = float("-inf") if mode == "max" else float("inf")
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """Returns True if early stopping should be triggered training."""
        improved = (
            value > self.best_value + self.min_delta if self.mode == "max"
            else value < self.best_value - self.min_delta
        )

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            logger.info(
                f"EarlyStopping: no improvement for {self.counter}/{self.patience} epochs"
            )
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info("EarlyStopping triggered!")

        return self.should_stop


# ─── Main Trainer ─────────────────────────────────────────

class Trainer:
    """
    SafeGuard AI Trainer.
    
    Args:
        model:        SafeGuardModel instance
        config:       Dict containing training config (from config.yaml)
        device:       'cuda' | 'cpu' | 'mps'
        log_dir:      Save path for training logs
        checkpoint_dir: Save path for checkpoints
    """

    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        device: str = "cuda",
        log_dir: str = "logs/training",
        checkpoint_dir: str = "checkpoints",
        project_name: str = "SafeGuard_AI",
    ):
        self.model = model
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)

        # Move model to device
        self.model.to(self.device)
        logger.info(f"Training on: {self.device}")

        # ── Optimizer ─────────────────────────────────────
        optim_cfg = config.get("optimizer", {})
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=optim_cfg.get("lr", 1e-4),
            weight_decay=optim_cfg.get("weight_decay", 1e-4),
            betas=tuple(optim_cfg.get("betas", [0.9, 0.999])),
        )

        # ── Scheduler ─────────────────────────────────────
        sched_cfg = config.get("scheduler", {})
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=sched_cfg.get("T_0", 10),
            T_mult=sched_cfg.get("T_mult", 2),
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )

        # ── Loss ──────────────────────────────────────────
        loss_cfg = config.get("loss", {})
        self.criterion = build_loss(
            loss_name=loss_cfg.get("name", "FocalLoss"),
            alpha=loss_cfg.get("alpha", 0.25),
            gamma=loss_cfg.get("gamma", 2.0),
            label_smoothing=loss_cfg.get("label_smoothing", 0.1),
            num_classes=2,
        )
        self.criterion.to(self.device)

        # ── AMP ───────────────────────────────────────────
        self.scaler = GradScaler(enabled=(self.device.type == "cuda"))

        # ── MixUp ─────────────────────────────────────────
        mixup_cfg = config.get("mixup", {})
        self.mixup_enabled = mixup_cfg.get("enabled", True)
        self.mixup_alpha = mixup_cfg.get("alpha", 0.4)

        # ── Gradient config ───────────────────────────────
        self.grad_clip = config.get("gradient_clip", 1.0)
        self.grad_accum_steps = config.get("gradient_accum_steps", 1)

        # ── Logging ───────────────────────────────────────
        log_cfg = config.get("logging", {})
        self.log_interval = log_cfg.get("log_interval", 10)

        self.epoch_logger = EpochLogger(
            log_dir=str(self.log_dir),
            project_name=project_name,
            config_snapshot=config,
        )

        # TensorBoard
        self.writer: Optional[SummaryWriter] = None
        if log_cfg.get("tensorboard", True):
            tb_dir = self.log_dir / "tensorboard" / self.epoch_logger.run_id
            self.writer = SummaryWriter(str(tb_dir))
            logger.info(f"TensorBoard: {tb_dir}")

        # ── Checkpoint manager ────────────────────────────
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=str(self.checkpoint_dir),
            metric_name="auc_roc",
            mode="max",
            save_top_k=config.get("save_top_k", 3),
        )

        # ── Early stopping ────────────────────────────────
        self.early_stopping = EarlyStopping(
            patience=config.get("early_stopping_patience", 10),
            mode="max",
        )

        # ── Metrics ───────────────────────────────────────
        self.train_metrics = MetricsAccumulator()
        self.val_metrics   = MetricsAccumulator()

        # ── State ─────────────────────────────────────────
        self.current_epoch = 0
        self.global_step = 0
        self.best_auc = 0.0

    # ─────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        resume_from: Optional[str] = None,
    ) -> None:
        """
        Main training loop.
        
        Args:
            train_loader: Training DataLoader
            val_loader:   Validation DataLoader
            epochs:       Number of epochs
            resume_from:  Path checkpoint to resume (None = train from scratch)
        """
        start_epoch = 1

        # Resume
        if resume_from:
            info = self.checkpoint_manager.load(
                self.model, resume_from,
                self.optimizer, self.scheduler,
                device=str(self.device),
            )
            start_epoch = info["epoch"] + 1
            logger.info(f"Resuming from epoch {start_epoch}")

        logger.info(
            f"\nStarting training: epochs={epochs} | "
            f"train_batches={len(train_loader)} | "
            f"val_batches={len(val_loader)}"
        )

        for epoch in range(start_epoch, epochs + 1):
            self.current_epoch = epoch
            self.epoch_logger.start_epoch(epoch)

            # ── Train ─────────────────────────────────────
            train_result = self._train_one_epoch(train_loader, epoch)

            # ── Validate ──────────────────────────────────
            val_result = self._validate(val_loader, epoch)

            # ── Scheduler step ────────────────────────────
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]

            # ── Log epoch ─────────────────────────────────
            is_best = self.epoch_logger.end_epoch(
                epoch=epoch,
                train_metrics=train_result.to_dict(),
                val_metrics=val_result.to_dict(),
                lr=current_lr,
                best_metric="auc_roc",
            )

            # ── TensorBoard ───────────────────────────────
            if self.writer:
                self._write_tensorboard(train_result, val_result, epoch, current_lr)

            # ── Checkpoint ────────────────────────────────
            self.checkpoint_manager.save(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                metrics=val_result.to_dict(),
                config=self.config,
            )

            # ── Early stopping ────────────────────────────
            if self.early_stopping(val_result.auc_roc):
                logger.info(f"Training stopped early at epoch {epoch}")
                break

        self.epoch_logger.finalize()
        if self.writer:
            self.writer.close()

    # ─────────────────────────────────────────────────────
    # One epoch
    # ─────────────────────────────────────────────────────

    def _train_one_epoch(
        self,
        loader: DataLoader,
        epoch: int,
    ) -> MetricResult:
        self.model.train()
        self.train_metrics._reset()

        num_batches = len(loader)
        epoch_loss = 0.0

        for batch_idx, batch in enumerate(loader):
            step_start = time.time()

            # ── Unpack & move to device ───────────────────
            rgb     = batch["rgb"].to(self.device, non_blocking=True)
            ela     = batch["ela"].to(self.device, non_blocking=True)
            srm     = batch["srm"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True)

            # ── MixUp ─────────────────────────────────────
            if self.mixup_enabled and np.random.random() < 0.5:
                rgb, ela, srm, targets_a, targets_b, lam = mixup_data(
                    rgb, ela, srm, targets, self.mixup_alpha
                )
                use_mixup = True
            else:
                use_mixup = False

            # ── Forward (AMP) ─────────────────────────────
            with autocast(enabled=(self.device.type == "cuda")):
                output = self.model(rgb, ela, srm)
                logits = output["logits"]

                if use_mixup:
                    loss = mixup_criterion(
                        self.criterion, logits, targets_a, targets_b, lam
                    )
                else:
                    loss = self.criterion(logits, targets)

                # Gradient accumulation
                loss = loss / self.grad_accum_steps

            # ── Backward ──────────────────────────────────
            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.grad_accum_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            # ── Metrics accumulate ────────────────────────
            actual_loss = loss.item() * self.grad_accum_steps
            epoch_loss += actual_loss

            # Use original targets (no mixup) for metrics
            eval_targets = targets if not use_mixup else targets_a
            self.train_metrics.update(
                output["probs"].float(),
                eval_targets,
                actual_loss,
            )

            self.global_step += 1

            # ── Log batch ─────────────────────────────────
            if (batch_idx + 1) % self.log_interval == 0:
                step_time = time.time() - step_start
                pbar_fill = (batch_idx + 1) / num_batches
                bar = self._progress_bar(pbar_fill, width=30)
                lr = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    f"  {bar} [{batch_idx+1:>4}/{num_batches}] "
                    f"loss={actual_loss:.4f} | "
                    f"lr={lr:.2e} | "
                    f"{step_time*1000:.0f}ms/batch"
                )

        return self.train_metrics.compute()

    def _validate(
        self,
        loader: DataLoader,
        epoch: int,
    ) -> MetricResult:
        self.model.eval()
        self.val_metrics._reset()

        with torch.no_grad():
            for batch in loader:
                rgb     = batch["rgb"].to(self.device, non_blocking=True)
                ela     = batch["ela"].to(self.device, non_blocking=True)
                srm     = batch["srm"].to(self.device, non_blocking=True)
                targets = batch["label"].to(self.device, non_blocking=True)

                with autocast(enabled=(self.device.type == "cuda")):
                    output = self.model(rgb, ela, srm)
                    loss = self.criterion(output["logits"], targets)

                self.val_metrics.update(
                    output["probs"].float(),
                    targets,
                    loss.item(),
                )

        return self.val_metrics.compute()

    # ─────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────

    def _progress_bar(self, fraction: float, width: int = 30) -> str:
        filled = int(fraction * width)
        bar = "█" * filled + "░" * (width - filled)
        return f"[{bar}]"

    def _write_tensorboard(
        self,
        train: MetricResult,
        val: MetricResult,
        epoch: int,
        lr: float,
    ) -> None:
        if not self.writer:
            return
        for key, value in train.to_dict().items():
            self.writer.add_scalar(f"train/{key}", value, epoch)
        for key, value in val.to_dict().items():
            self.writer.add_scalar(f"val/{key}", value, epoch)
        self.writer.add_scalar("train/lr", lr, epoch)