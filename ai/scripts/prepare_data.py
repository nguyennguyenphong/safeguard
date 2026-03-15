"""
scripts/prepare_data.py
SafeGuard AI — Data Preparation Script

This script creates train/val/test splits from raw data.

Usage:
    python scripts/prepare_data.py --config configs/config.yaml

Output:
    data/splits/train.csv
    data/splits/val.csv
    data/splits/test.csv
"""

import argparse
import csv
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from src.utils.logger import get_logger

logger = get_logger("prepare_data", log_dir="logs/training")

# Supported image extensions
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ─── Per-dataset loaders ──────────────────────────────────

def scan_celeb_df(root: str) -> List[Tuple[str, int, str]]:
    """
    Celeb-DF structure:
        Celeb-real/       -> label 0
        Celeb-synthesis/  -> label 1
        YouTube-real/     -> label 0
    """
    samples = []
    root = Path(root)

    for folder, label in [
        ("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)
    ]:
        folder_path = root / folder
        if not folder_path.exists():
            logger.warning(f"Celeb-DF: {folder_path} not found")
            continue
        for img in folder_path.rglob("*"):
            if img.suffix.lower() in IMG_EXTS:
                samples.append((str(img), label, "celeb_df"))

    logger.info(f"Celeb-DF: {len(samples)} samples")
    return samples


def scan_faceforensics(root: str, compression: str = "c23") -> List[Tuple[str, int, str]]:
    """
    FF++ structure:
        original_sequences/youtube/  -> label 0
        manipulated_sequences/Deepfakes/{compression}/  -> label 1
        manipulated_sequences/Face2Face/{compression}/  -> label 1
        etc.
    """
    samples = []
    root = Path(root)

    # Real
    real_path = root / "original_sequences" / "youtube" / compression / "frames"
    if real_path.exists():
        for img in real_path.rglob("*"):
            if img.suffix.lower() in IMG_EXTS:
                samples.append((str(img), 0, "faceforensics"))
    else:
        # Try alternative structure
        real_path_alt = root / "original_sequences" / "youtube"
        for img in real_path_alt.rglob("*"):
            if img.suffix.lower() in IMG_EXTS:
                samples.append((str(img), 0, "faceforensics"))

    # Fake
    manip_root = root / "manipulated_sequences"
    for method in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
        method_path = manip_root / method / compression / "frames"
        if not method_path.exists():
            method_path = manip_root / method
        for img in method_path.rglob("*"):
            if img.suffix.lower() in IMG_EXTS:
                samples.append((str(img), 1, "faceforensics"))

    logger.info(f"FaceForensics++: {len(samples)} samples (compression={compression})")
    return samples


def scan_dfdc(root: str) -> List[Tuple[str, int, str]]:
    """
    DFDC structure:
        dfdc_train_part_XX/
            metadata.json  -> contain labels
            *.mp4 or extracted frames/
    Assume that frames have already been extracted into:
        dfdc_train_part_XX/frames/real/ và /fake/
    """
    samples = []
    root = Path(root)

    for part_dir in sorted(root.glob("dfdc_train_part_*")):
        for label_str, label_int in [("real", 0), ("fake", 1)]:
            class_dir = part_dir / "frames" / label_str
            if not class_dir.exists():
                # Try flat structure
                class_dir = part_dir / label_str
            for img in class_dir.rglob("*"):
                if img.suffix.lower() in IMG_EXTS:
                    samples.append((str(img), label_int, "dfdc"))

    logger.info(f"DFDC: {len(samples)} samples")
    return samples


def scan_ps_battles(root: str) -> List[Tuple[str, int, str]]:
    """
    PS-Battles structure:
        original/  -> label 0
        fake/      -> label 1
    """
    samples = []
    root = Path(root)

    for folder, label in [("original", 0), ("fake", 1)]:
        folder_path = root / folder
        if not folder_path.exists():
            logger.warning(f"PS-Battles: {folder_path} not found")
            continue
        for img in folder_path.rglob("*"):
            if img.suffix.lower() in IMG_EXTS:
                samples.append((str(img), label, "ps_battles"))

    logger.info(f"PS-Battles: {len(samples)} samples")
    return samples


def scan_genimage(root: str) -> List[Tuple[str, int, str]]:
    """
    GenImage structure:
        train/
            real/
            fake/
        val/
            real/
            fake/
    """
    samples = []
    root = Path(root)

    for split_dir in root.glob("*"):
        if not split_dir.is_dir():
            continue
        for label_str, label_int in [("real", 0), ("fake", 1), ("imagenet", 0), ("ai-generated", 1)]:
            class_dir = split_dir / label_str
            if not class_dir.exists():
                continue
            for img in class_dir.rglob("*"):
                if img.suffix.lower() in IMG_EXTS:
                    samples.append((str(img), label_int, "genimage"))

    logger.info(f"GenImage: {len(samples)} samples")
    return samples


# ─── Split logic ──────────────────────────────────────────

def split_samples(
    samples: List[Tuple[str, int, str]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[list, list, list]:
    """Split the dataset into train/val/test according to the specified ratios."""
    random.seed(seed)
    random.shuffle(samples)

    n = len(samples)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train = samples[:n_train]
    val   = samples[n_train:n_train + n_val]
    test  = samples[n_train + n_val:]

    return train, val, test


def save_csv(
    samples: List[Tuple[str, int, str]],
    split: str,
    out_path: str,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label", "source", "split"])
        for img_path, label, source in samples:
            writer.writerow([img_path, label, source, split])

    n_real = sum(1 for _, l, _ in samples if l == 0)
    n_fake = sum(1 for _, l, _ in samples if l == 1)
    logger.info(
        f"Saved {split} CSV -> {out_path} | "
        f"total={len(samples)} | real={n_real} | fake={n_fake}"
    )


# ─── Main ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SafeGuard AI Data Preparation")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio",   type=float, default=0.15)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--max-per-dataset", type=int, default=None,
                        help="Giới hạn số sample mỗi dataset (None = tất cả)")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    ds_cfg  = config["datasets"]
    paths   = config["paths"]

    # ── Collect all samples ───────────────────────────────
    all_samples = []

    scanners = {
        "celeb_df":      (scan_celeb_df,      ds_cfg.get("celeb_df",      {}).get("enabled", True)),
        "faceforensics": (scan_faceforensics,  ds_cfg.get("faceforensics", {}).get("enabled", True)),
        "dfdc":          (scan_dfdc,           ds_cfg.get("dfdc",          {}).get("enabled", True)),
        "ps_battles":    (scan_ps_battles,     ds_cfg.get("ps_battles",    {}).get("enabled", True)),
        "genimage":      (scan_genimage,       ds_cfg.get("genimage",      {}).get("enabled", True)),
    }

    for name, (scanner_fn, enabled) in scanners.items():
        if not enabled:
            logger.info(f"Skipping {name} (disabled in config)")
            continue
        ds_path = ds_cfg.get(name, {}).get("path", f"data/raw/{name}")
        if not Path(ds_path).exists():
            logger.warning(f"{name}: path {ds_path} not found, skipping")
            continue

        if name == "faceforensics":
            compression = ds_cfg["faceforensics"].get("compression", ["c23"])[0]
            samples = scanner_fn(ds_path, compression)
        else:
            samples = scanner_fn(ds_path)

        if args.max_per_dataset:
            random.seed(args.seed)
            random.shuffle(samples)
            samples = samples[:args.max_per_dataset]

        all_samples.extend(samples)

    if not all_samples:
        logger.error("No samples found! Check dataset paths in config.yaml")
        return

    logger.info(f"\nTotal samples collected: {len(all_samples)}")

    # ── Split ─────────────────────────────────────────────
    train_samples, val_samples, test_samples = split_samples(
        all_samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    # ── Save CSVs ─────────────────────────────────────────
    splits_dir = paths["splits_dir"]
    save_csv(train_samples, "train", f"{splits_dir}/train.csv")
    save_csv(val_samples,   "val",   f"{splits_dir}/val.csv")
    save_csv(test_samples,  "test",  f"{splits_dir}/test.csv")

    logger.info("\nData preparation complete!")


if __name__ == "__main__":
    main()