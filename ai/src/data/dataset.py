"""
src/data/dataset.py
SafeGuard AI — DeepfakeDataset

Supports 5 datasets:

- Celeb-DF
- FaceForensics++
- DFDC
- PS-Battles
- GenImage

Each sample returns 3 input branches:
rgb_tensor:  (3, 224, 224) — original RGB image
ela_tensor:  (3, 224, 224) — Error Level Analysis
srm_tensor:  (30, 224, 224) — SRM noise maps
label:       0 (real) or 1 (fake)
meta:        dict containing source information
"""

import os
import csv
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from src.data.preprocessing import ImagePreprocessor, extract_srm_noise
from src.data.augmentation import SyncedTransform, build_train_transforms, build_val_transforms
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─── Sample class ─────────────────────────────────────────

class Sample:
    """Represents a sample in the dataset."""
    __slots__ = ("image_path", "label", "source", "split")

    def __init__(self, image_path: str, label: int, source: str, split: str = "train"):
        self.image_path = image_path
        self.label = label        # 0=real, 1=fake
        self.source = source      # "celeb_df", "faceforensics", etc.
        self.split = split


# ─── Dataset Loaders ──────────────────────────────────────

def load_samples_from_csv(csv_path: str) -> List[Sample]:
    """
    Load samples from a CSV file.
    image_path, label (0/1), source, split
    """
    samples = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(
                Sample(
                    image_path=row["image_path"],
                    label=int(row["label"]),
                    source=row.get("source", "unknown"),
                    split=row.get("split", "train"),
                )
            )
    logger.info(
        f"Loaded {len(samples)} samples from {Path(csv_path).name} | "
        f"real={sum(1 for s in samples if s.label==0)} | "
        f"fake={sum(1 for s in samples if s.label==1)}"
    )
    return samples


def load_samples_from_directory(
    data_dir: str,
    source_name: str,
    split: str = "train",
) -> List[Sample]:
    """
    Load samples from a directory.
        data_dir/
            real/  -> label 0
            fake/  -> label 1
    """
    samples = []
    data_path = Path(data_dir)

    for label_str, label_int in [("real", 0), ("fake", 1)]:
        class_dir = data_path / label_str
        if not class_dir.exists():
            logger.warning(f"Directory not found: {class_dir}")
            continue
        for img_path in class_dir.glob("*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                samples.append(
                    Sample(str(img_path), label_int, source_name, split)
                )

    logger.info(f"[{source_name}/{split}] {len(samples)} samples loaded")
    return samples


# ─── Main Dataset ─────────────────────────────────────────

class DeepfakeDataset(Dataset):
    """
    Multi-branch dataset for SafeGuard AI.

    Args:
        samples:      List[Sample] — list of samples  
        split:        'train' | 'val' | 'test'  
        image_size:   Output size (default 224)  
        ela_quality:  JPEG quality for ELA (default 92)  
        ela_scale:    Amplification scale for ELA (default 15)  
        face_detect:  Whether to crop faces (default True)  
        transform:    Albumentations SyncedTransform (None = build automatically)  
        cache_ela:    Cache ELA in memory (False if the dataset is large)
    """

    def __init__(
        self,
        samples: List[Sample],
        split: str = "train",
        image_size: int = 224,
        ela_quality: int = 92,
        ela_scale: float = 15.0,
        face_detect: bool = True,
        transform: Optional[SyncedTransform] = None,
        cache_ela: bool = False,
    ):
        self.samples = samples
        self.split = split
        self.image_size = image_size
        self.cache_ela = cache_ela
        self._ela_cache: Dict[str, np.ndarray] = {}

        # Preprocessor
        self.preprocessor = ImagePreprocessor(
            image_size=image_size,
            ela_quality=ela_quality,
            ela_scale=ela_scale,
            face_detection=face_detect,
        )

        # Transform
        if transform is not None:
            self.transform = transform
        else:
            if split == "train":
                albu_transform = build_train_transforms(image_size)
            else:
                albu_transform = build_val_transforms(image_size)
            self.transform = SyncedTransform(albu_transform)

        # Class weights for sampler
        labels = [s.label for s in samples]
        n_total = len(labels)
        n_fake = sum(labels)
        n_real = n_total - n_fake
        self.class_weights = {
            0: n_total / (2 * n_real) if n_real > 0 else 1.0,
            1: n_total / (2 * n_fake) if n_fake > 0 else 1.0,
        }

        logger.info(
            f"DeepfakeDataset [{split}] | {len(samples)} samples | "
            f"real={n_real} | fake={n_fake} | "
            f"class_weights={self.class_weights}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # ── Load image ─────────────────────────────────────
        try:
            img = Image.open(sample.image_path).convert("RGB")
            img_array = np.array(img)
        except Exception as e:
            logger.warning(f"Failed to load {sample.image_path}: {e}, using blank")
            img_array = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

        # ── Preprocess ───────────────────────────────────
        processed = self.preprocessor.process(image_array=img_array)
        rgb = processed["rgb"]    # (H, W, 3) uint8
        ela = processed["ela"]    # (H, W, 3) uint8

        # ── Augmentation ─────────────────────────────────
        rgb_tensor, ela_tensor = self.transform(rgb, ela)
        # rgb_tensor, ela_tensor: torch.Tensor (3, H, W) float32

        # ── SRM noise (Calculated from rgb then augment) ──────────
        # Convert tensor back to numpy for SRM
        rgb_np = (rgb_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        # Denormalize before computing SRM
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb_denorm = np.clip((rgb_np * std + mean) * 255, 0, 255).astype(np.uint8)
        srm_np = extract_srm_noise(rgb_denorm)     # (30, H, W) float32
        srm_tensor = torch.from_numpy(srm_np)

        # ── Label ────────────────────────────────────────
        label = torch.tensor(sample.label, dtype=torch.long)

        return {
            "rgb":    rgb_tensor,           # (3, H, W) float32
            "ela":    ela_tensor,           # (3, H, W) float32
            "srm":    srm_tensor,           # (30, H, W) float32
            "label":  label,                # scalar long
            "meta": {
                "path":   sample.image_path,
                "source": sample.source,
                "split":  sample.split,
            }
        }

    def get_weighted_sampler(self) -> WeightedRandomSampler:
        """Create WeightedRandomSampler from class weights."""
        weights = [self.class_weights[s.label] for s in self.samples]
        return WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.float),
            num_samples=len(weights),
            replacement=True,
        )


# ─── DataLoader Factory ───────────────────────────────────

def build_dataloaders(
    train_csv: str,
    val_csv: str,
    test_csv: Optional[str] = None,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 8,
    pin_memory: bool = True,
    use_weighted_sampler: bool = True,
    **dataset_kwargs,
) -> Dict[str, DataLoader]:
    """
    Build train/val/test DataLoaders from CSV splits.
    
    Returns:
        Dict with keys 'train', 'val', (optional) 'test'
    """
    loaders = {}

    # Train
    train_samples = load_samples_from_csv(train_csv)
    train_ds = DeepfakeDataset(train_samples, split="train",
                               image_size=image_size, **dataset_kwargs)
    sampler = train_ds.get_weighted_sampler() if use_weighted_sampler else None
    loaders["train"] = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    # Val
    val_samples = load_samples_from_csv(val_csv)
    val_ds = DeepfakeDataset(val_samples, split="val",
                             image_size=image_size, **dataset_kwargs)
    loaders["val"] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # Test (optional)
    if test_csv and Path(test_csv).exists():
        test_samples = load_samples_from_csv(test_csv)
        test_ds = DeepfakeDataset(test_samples, split="test",
                                  image_size=image_size, **dataset_kwargs)
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return loaders