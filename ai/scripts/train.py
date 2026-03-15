"""
scripts/train.py
SafeGuard AI — Training Entry Point

Usage:
    # Train from scratch
    python scripts/train.py --config configs/config.yaml

    # Resume from a checkpoint
    python scripts/train.py --config configs/config.yaml \
        --resume checkpoints/epoch_015_auc_roc_0.9452.pt

    # Override config from the command line
    python scripts/train.py --config configs/config.yaml \
        --batch-size 16 --epochs 30 --lr 5e-5
"""

import argparse
import os
import random
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import yaml

from src.models.safeguard_model import SafeGuardModel
from src.data.dataset import build_dataloaders
from src.training.trainer import Trainer
from src.utils.logger import get_logger

logger = get_logger("train", log_dir="logs/training")


def set_seed(seed: int) -> None:
    """Reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description="SafeGuard AI Training")
    parser.add_argument("--config",     default="configs/config.yaml",
                        help="Path to config YAML")
    parser.add_argument("--resume",     default=None,
                        help="Checkpoint path để resume training")
    parser.add_argument("--device",     default=None,
                        help="Override device: cuda | cpu | mps")
    parser.add_argument("--epochs",     type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Không load pretrained backbone weights")
    parser.add_argument("--fusion",     default=None,
                        choices=["attention", "concat"])
    parser.add_argument("--debug",      action="store_true",
                        help="Debug mode: 2 batches chỉ")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def apply_overrides(config: dict, args) -> dict:
    """Ghi đè config bằng command-line args."""
    if args.device:
        config["project"]["device"] = args.device
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["optimizer"]["lr"] = args.lr
    if args.fusion:
        config["model"]["fusion"]["method"] = args.fusion
    return config


def main():
    args = parse_args()

    # ── Load & override config ────────────────────────────
    config = load_config(args.config)
    config = apply_overrides(config, args)

    # ── Seed ─────────────────────────────────────────────
    seed = config.get("project", {}).get("seed", 42)
    set_seed(seed)
    logger.info(f"Random seed: {seed}")

    # ── Device ───────────────────────────────────────────
    device_cfg = config["project"].get("device", "cuda")
    if not torch.cuda.is_available() and device_cfg == "cuda":
        logger.warning("CUDA not available, falling back to CPU")
        device_cfg = "cpu"
    device = device_cfg
    logger.info(f"Device: {device}")

    # ── Paths ─────────────────────────────────────────────
    paths   = config["paths"]
    train_csv = f"{paths['splits_dir']}/train.csv"
    val_csv   = f"{paths['splits_dir']}/val.csv"
    test_csv  = f"{paths['splits_dir']}/test.csv"

    # Check splits exist
    for csv_path, split in [(train_csv, "train"), (val_csv, "val")]:
        if not Path(csv_path).exists():
            logger.error(
                f"{split} CSV not found: {csv_path}\n"
                "Run: python scripts/prepare_data.py --config configs/config.yaml"
            )
            sys.exit(1)

    # ── DataLoaders ───────────────────────────────────────
    train_cfg = config["training"]
    pre_cfg   = config["preprocessing"]

    logger.info("Building dataloaders...")
    loaders = build_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv if Path(test_csv).exists() else None,
        image_size=pre_cfg.get("image_size", 224),
        batch_size=train_cfg["batch_size"],
        num_workers=train_cfg.get("num_workers", 8),
        pin_memory=train_cfg.get("pin_memory", True),
        use_weighted_sampler=True,
        ela_quality=pre_cfg["ela"]["quality"],
        ela_scale=pre_cfg["ela"]["scale"],
        face_detect=pre_cfg.get("face_detection", True),
    )

    # Debug mode
    if args.debug:
        from torch.utils.data import Subset
        for split, loader in loaders.items():
            subset = Subset(loader.dataset, list(range(min(64, len(loader.dataset)))))
            loaders[split] = torch.utils.data.DataLoader(
                subset, batch_size=4, shuffle=(split == "train"), num_workers=0
            )
        logger.info("Debug mode: using small subsets")

    # ── Model ─────────────────────────────────────────────
    model_cfg = config["model"]
    logger.info("Building SafeGuardModel...")

    model = SafeGuardModel(
        feature_dim=model_cfg["efficientnet_rgb"]["feature_dim"],
        hidden_dim=model_cfg["fusion"]["hidden_dim"],
        num_classes=model_cfg["fusion"]["num_classes"],
        dropout=model_cfg["fusion"]["dropout"],
        fusion=model_cfg["fusion"]["method"],
        pretrained=not args.no_pretrained,
        efficientnet_backbone=model_cfg["efficientnet_rgb"]["backbone"],
        swin_backbone=model_cfg["swin"]["backbone"],
        num_srm_filters=model_cfg["srm_cnn"]["num_srm_filters"],
    )

    # Log model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"\n{'='*60}\n"
        f"  Model: SafeGuardModel\n"
        f"  Total params:     {total_params:>15,}\n"
        f"  Trainable params: {trainable_params:>15,}\n"
        f"  Fusion method:    {model_cfg['fusion']['method']}\n"
        f"{'='*60}"
    )

    # ── Trainer ───────────────────────────────────────────
    trainer = Trainer(
        model=model,
        config=train_cfg,
        device=device,
        log_dir=paths["log_dir"],
        checkpoint_dir=paths["checkpoint_dir"],
        project_name=config["project"]["name"],
    )

    # ── Train ─────────────────────────────────────────────
    logger.info("Starting training...")
    trainer.fit(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=train_cfg["epochs"],
        resume_from=args.resume,
    )

    # ── Final evaluation on test set ──────────────────────
    if "test" in loaders:
        logger.info("Running final evaluation on test set...")
        test_result = trainer._validate(loaders["test"], epoch=0)
        logger.info(f"\n{test_result.summary('TEST')}")
        trainer.epoch_logger.finalize(test_metrics=test_result.to_dict())
    else:
        trainer.epoch_logger.finalize()

    logger.info("Training complete!")


if __name__ == "__main__":
    main()