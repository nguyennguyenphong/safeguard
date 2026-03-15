"""
src/utils/ela.py
SafeGuard AI — Error Level Analysis (ELA)

ELA is an image forensics technique:

- Re-save the image at a lower JPEG quality
- Compute the difference between the original image and the re-encoded image
- Edited regions will show higher error levels than original regions
  because they have not undergone the same number of JPEG compression cycles
"""

import io
import numpy as np
from PIL import Image
from typing import Tuple, Union


def compute_ela(
    image: Union[Image.Image, np.ndarray],
    quality: int = 92,
    scale: float = 15.0,
    shift_max: int = 20,
) -> np.ndarray:
    """
    Compute Error Level Analysis for an image.

    Algorithm:
    1. Re-encode the image to JPEG with lower quality  
    2. Decode it again  
    3. Compute |original_image - reencoded_image| * scale  
    4. Clip to [0, 255]

    Args:
        image:     PIL Image or numpy array (H, W, 3), RGB, uint8  
        quality:   JPEG quality used for re-encoding (lower = larger error)  
        scale:     Error amplification factor to make differences more visible  
        shift_max: Not used in this version (reserved for future use)

    Returns:
        ela_image: numpy array (H, W, 3), uint8 — scaled ELA image
    """
    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image.astype(np.uint8), mode="RGB")
    else:
        pil_img = image.convert("RGB")

    # Re-encode image to JPEG with lower quality
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    reencoded = Image.open(buffer).convert("RGB")

    # Compute ELA
    orig_arr = np.array(pil_img, dtype=np.float32)
    reen_arr = np.array(reencoded, dtype=np.float32)

    ela_arr = np.abs(orig_arr - reen_arr) * scale
    ela_arr = np.clip(ela_arr, 0, 255).astype(np.uint8)

    return ela_arr


def compute_ela_multiscale(
    image: Union[Image.Image, np.ndarray],
    qualities: Tuple[int, ...] = (70, 80, 92),
    scale: float = 15.0,
) -> np.ndarray:
    """
    Multi-scale ELA: aggregate ELA at multiple quality levels.
    Each quality produces one channel -> stacked into (H, W, 3).

    Useful for detecting both subtle edits (high quality) and heavy edits (low quality).
    """
    assert len(qualities) == 3, "Exactly 3 quality values are required to create a 3-channel ELA."

    channels = []
    for q in qualities:
        ela = compute_ela(image, quality=q, scale=scale)
        # Take the average of the 3 RGB channels of ELA -> 1-channel grayscale.
        channels.append(ela.mean(axis=2))

    return np.stack(channels, axis=2).astype(np.uint8)


def ela_to_pil(ela_array: np.ndarray) -> Image.Image:
    """Convert the ELA numpy array to a PIL Image."""
    return Image.fromarray(ela_array, mode="RGB")


# ─── Quick test ───────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        img = Image.open(sys.argv[1])
        ela = compute_ela(img)
        ela_pil = ela_to_pil(ela)
        out_path = sys.argv[1].replace(".", "_ela.")
        ela_pil.save(out_path)
        print(f"ELA saved to: {out_path}")
    else:
        # Test on a random image
        dummy = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        ela = compute_ela(dummy)
        print(f"ELA shape: {ela.shape}, dtype: {ela.dtype}")
        print(f"ELA mean: {ela.mean():.2f}, max: {ela.max()}")