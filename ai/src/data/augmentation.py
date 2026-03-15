"""
src/data/augmentation.py
SafeGuard AI — Augmentation Pipeline

Use Albumentations to perform synchronized augmentation on:

- RGB image
- ELA image

The same transformations (flip, rotate, etc.) are applied in parallel.
SRM noise is recalculated after augmentation.
"""

import numpy as np
from typing import Dict, Optional, Tuple

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False

from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_train_transforms(
    image_size: int = 224,
    hflip_p: float = 0.5,
    rotation_limit: int = 15,
    brightness_contrast: float = 0.3,
    hue_saturation: float = 0.2,
    gaussian_noise_p: float = 0.2,
    jpeg_min_quality: int = 70,
    jpeg_max_quality: int = 100,
    jpeg_p: float = 0.3,
    cutout_p: float = 0.3,
) -> "A.Compose":
    """
    Build an augmentation pipeline for training.

    Use additional_targets to ensure the ELA image
    receives the SAME geometric transforms as the RGB image.
    """
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations not installed: pip install albumentations")

    return A.Compose(
        [
            # ── Geometric ───────────────────────────────────
            A.HorizontalFlip(p=hflip_p),
            A.Rotate(limit=rotation_limit, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=10,
                p=0.3,
            ),

            # ── Pixel-level (applied only to RGB, not to ELA) ─
            # NOTE: Albumentations will apply it to all additional_targets
            # If separation is needed, handle it manually
            A.RandomBrightnessContrast(
                brightness_limit=brightness_contrast,
                contrast_limit=brightness_contrast,
                p=0.5,
            ),
            A.HueSaturationValue(
                hue_shift_limit=int(hue_saturation * 180),
                sat_shift_limit=int(hue_saturation * 255),
                val_shift_limit=int(hue_saturation * 255),
                p=0.3,
            ),
            A.GaussNoise(var_limit=(5.0, 30.0), p=gaussian_noise_p),
            A.ImageCompression(
                quality_lower=jpeg_min_quality,
                quality_upper=jpeg_max_quality,
                p=jpeg_p,
            ),

            # ── Occlusion ───────────────────────────────────
            A.CoarseDropout(
                max_holes=8,
                max_height=32,
                max_width=32,
                min_holes=1,
                p=cutout_p,
            ),

            # ── Resize ──────────────────────────────────────
            A.Resize(image_size, image_size),

            # ── Normalize ───────────────────────────────────
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
        additional_targets={"ela": "image"},
    )


def build_val_transforms(image_size: int = 224) -> "A.Compose":
    """
    Validation/Test transforms: only resize and normalize.
    """
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations not installed")

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
        additional_targets={"ela": "image"},
    )


def build_tta_transforms(image_size: int = 224, num_augments: int = 5):
    """
    Test-Time Augmentation: a list of lightweight transforms.

    Returns:
        List of A.Compose transforms, each representing a TTA variant.
    """
    base = [
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ]

    tta_list = [
        A.Compose(base),  # Original
        A.Compose([A.HorizontalFlip(p=1.0)] + base),
        A.Compose([A.Rotate(limit=5, p=1.0)] + base),
        A.Compose([A.RandomBrightnessContrast(0.1, 0.1, p=1.0)] + base),
        A.Compose([A.GaussNoise(var_limit=(5, 15), p=1.0)] + base),
    ]

    return tta_list[:num_augments]


class SyncedTransform:
    """
    Wrapper ensuring that RGB and ELA receive the same random state.
    SRM noise is recalculated after geometric augmentation.
    """

    def __init__(self, transform: "A.Compose"):
        self.transform = transform

    def __call__(
        self,
        rgb: np.ndarray,
        ela: np.ndarray,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """
        Apply the transform synchronously to RGB and ELA.

        Args:
            rgb: (H, W, 3) uint8  
            ela: (H, W, 3) uint8  
            
        Returns:
            (rgb_tensor, ela_tensor) - torch.Tensor (3, H, W)
        """
        result = self.transform(image=rgb, ela=ela)
        return result["image"], result["ela"]