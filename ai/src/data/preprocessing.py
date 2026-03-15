"""
src/data/preprocessing.py
SafeGuard AI — Preprocessing Pipeline

Processing steps:

1. Face detection & crop
2. ELA image generation
3. SRM noise extraction (30 filters)
4. Normalize and resize to 224×224
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, Optional, Tuple, Union

from src.utils.ela import compute_ela
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─── SRM Filter Bank ──────────────────────────────────────

def build_srm_filters() -> np.ndarray:
    """
    Build 30 SRM (Steganalysis Rich Model) kernels.

    These filters capture extremely small statistical noise in images,
    which is useful for detecting traces of digital manipulation.

    Returns:
        filters: ndarray (30, 5, 5), dtype float32
    """
    # 5x5 SRM basic kernels (from Fridrich & Kodovsky 2012)
    SRM_FILTERS_RAW = [
        # 1st order horizontal
        [[0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0],
         [-1, 2, -1, 0, 0],
         [0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0]],
        # 1st order vertical
        [[0, 0, -1, 0, 0],
         [0, 0, 2, 0, 0],
         [0, 0, -1, 0, 0],
         [0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0]],
        # 2nd order horizontal
        [[0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0],
         [1, -2, 1, 0, 0],
         [0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0]],
        # 2nd order diagonal
        [[-1, 2, -1, 0, 0],
         [2, -4, 2, 0, 0],
         [-1, 2, -1, 0, 0],
         [0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0]],
        # 3rd order
        [[0, 0, 0, 0, 0],
         [0, 1, -2, 1, 0],
         [0, -2, 4, -2, 0],
         [0, 1, -2, 1, 0],
         [0, 0, 0, 0, 0]],
    ]

    filters = []

    # Start with 5 base filters.
    for f in SRM_FILTERS_RAW:
        kernel = np.array(f, dtype=np.float32)
        # Normalize
        abs_sum = np.abs(kernel).sum()
        if abs_sum > 0:
            kernel /= abs_sum
        filters.append(kernel)

    # Create 25 additional filters by rotating and transforming them.
    base_filters = list(filters)
    for kernel in base_filters:
        for k in range(1, 4):              # Rotate 90°, 180°, 270°
            rotated = np.rot90(kernel, k)
            filters.append(rotated.copy())
        if len(filters) >= 30:
            break

    # Ensure there are 30 in total.
    while len(filters) < 30:
        # Add Laplacian-based filters
        lap = np.zeros((5, 5), dtype=np.float32)
        lap[2, 2] = 4
        lap[1, 2] = lap[3, 2] = lap[2, 1] = lap[2, 3] = -1
        noise = np.random.randn(5, 5).astype(np.float32) * 0.01
        lap += noise
        abs_sum = np.abs(lap).sum()
        if abs_sum > 0:
            lap /= abs_sum
        filters.append(lap)

    return np.array(filters[:30], dtype=np.float32)


# Pre-compute SRM filters to speed up processing
SRM_FILTERS = build_srm_filters()


def extract_srm_noise(
    image: Union[np.ndarray, Image.Image],
) -> np.ndarray:
    """
    Apply 30 SRM filters to a grayscale image.

    Process:
    1. Convert to grayscale  
    2. Normalize to [0, 1]  
    3. Apply each filter -> 30 feature maps  
    4. Stack into a tensor (30, H, W)
    
    Args:
        image: RGB image (H, W, 3) or PIL Image
        
    Returns:
        srm_features: ndarray (30, H, W), float32
    """
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))

    # Convert to grayscale
    gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32) / 255.0

    h, w = gray.shape
    feature_maps = []

    for kernel in SRM_FILTERS:
        # Apply filter with padding to avoid border artifacts
        filtered = cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT)
        feature_maps.append(filtered)

    return np.stack(feature_maps, axis=0)  # (30, H, W)


# ─── Face Detection ───────────────────────────────────────

class FaceDetector:
    """
    Face detector using OpenCV Haar Cascade (fast, no GPU required).
    It can be replaced with MTCNN or RetinaFace for higher accuracy.
    """

    def __init__(self, margin: float = 0.3):
        self.margin = margin
        # Load pre-trained cascade
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            logger.warning("Haar cascade not found, face detection disabled")
            self.detector = None

    def detect_and_crop(
        self,
        image: np.ndarray,
        target_size: int = 224,
    ) -> Optional[np.ndarray]:
        """
        Detect the first face and crop it with a margin.
        
        Returns:
            Cropped face array (target_size, target_size, 3) or None.
        """
        if self.detector is None:
            return cv2.resize(image, (target_size, target_size))

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        if len(faces) == 0:
            # No face detected -> resize the entire image.
            return cv2.resize(image, (target_size, target_size))

        # Choose the face with the largest area
        face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = face

        # Add margin
        mw = int(w * self.margin)
        mh = int(h * self.margin)
        x1 = max(0, x - mw)
        y1 = max(0, y - mh)
        x2 = min(image.shape[1], x + w + mw)
        y2 = min(image.shape[0], y + h + mh)

        cropped = image[y1:y2, x1:x2]
        return cv2.resize(cropped, (target_size, target_size))


# ─── Full Preprocessing Pipeline ─────────────────────────

class ImagePreprocessor:
    """
    Complete processing pipeline: from the original image -> 3 branches.

    Outputs:
        rgb_image:  (3, H, W) tensor — normalized original image  
        ela_image:  (3, H, W) tensor — ELA image  
        srm_noise:  (30, H, W) tensor — SRM noise features (used outside this pipeline)
    """

    def __init__(
        self,
        image_size: int = 224,
        ela_quality: int = 92,
        ela_scale: float = 15.0,
        face_detection: bool = True,
        face_margin: float = 0.3,
    ):
        self.image_size = image_size
        self.ela_quality = ela_quality
        self.ela_scale = ela_scale

        self.face_detector = FaceDetector(margin=face_margin) if face_detection else None

        # ImageNet mean & std for normalize
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def process(
        self,
        image_path: Optional[str] = None,
        image_array: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Process a single image from a file path or a numpy array.

        Returns:
            {
                "rgb": (H, W, 3) uint8,
                "ela": (H, W, 3) uint8,
                "srm": (30, H, W) float32,
                "original": (H, W, 3) uint8 — original image before normalization
            }
        """
        # Load image
        if image_array is None:
            img = Image.open(image_path).convert("RGB")
            image_array = np.array(img)
        else:
            img = Image.fromarray(image_array.astype(np.uint8), "RGB")

        # Face detection & crop
        if self.face_detector:
            processed = self.face_detector.detect_and_crop(
                image_array, self.image_size
            )
        else:
            processed = cv2.resize(image_array, (self.image_size, self.image_size))

        original = processed.copy()

        # ELA
        ela = compute_ela(processed, quality=self.ela_quality, scale=self.ela_scale)

        # SRM noise
        srm = extract_srm_noise(processed)

        return {
            "rgb": processed,       # (H, W, 3) uint8
            "ela": ela,             # (H, W, 3) uint8
            "srm": srm,             # (30, H, W) float32
            "original": original,   # (H, W, 3) uint8
        }

    def normalize_rgb(self, image: np.ndarray) -> np.ndarray:
        """Normalize (H, W, 3) uint8 -> (H, W, 3) float32 (ImageNet stats)."""
        img = image.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return img

    def normalize_ela(self, ela: np.ndarray) -> np.ndarray:
        """Normalize ELA image (H, W, 3) uint8 -> float32."""
        return ela.astype(np.float32) / 255.0