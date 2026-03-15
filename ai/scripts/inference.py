"""
scripts/inference.py
SafeGuard AI — Inference Script

Analyze an image and return:

- Result: REAL or FAKE
- Confidence score
- Branch-level analysis
- Full JSON output

Usage:
    python scripts/inference.py \
        --image path/to/image.jpg \
        --checkpoint checkpoints/best_model.pt \
        --output result.json

    # Batch inference from folder
    python scripts/inference.py \
        --image-dir path/to/images/ \
        --checkpoint checkpoints/best_model.pt \
        --output results/
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.models.safeguard_model import SafeGuardModel
from src.data.preprocessing import ImagePreprocessor, extract_srm_noise
from src.data.augmentation import build_val_transforms, SyncedTransform
from src.utils.logger import get_logger

logger = get_logger("inference", log_dir="logs/inference")


class SafeGuardInference:
    """
    Inference engine cho SafeGuard AI.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device:          'cuda' | 'cpu' | 'mps'
        image_size:      Input image size
        threshold:       Confidence threshold for classification default=0.5
        tta:             Test-Time Augmentation
        tta_num:         Number of TTA augment
    """

    LABELS = {0: "REAL", 1: "FAKE"}

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        image_size: int = 224,
        threshold: float = 0.5,
        tta: bool = False,
        tta_num: int = 5,
    ):
        self.device = torch.device(
            device if torch.cuda.is_available() else "cpu"
        )
        self.threshold = threshold
        self.tta = tta
        self.tta_num = tta_num

        # Preprocessor
        self.preprocessor = ImagePreprocessor(
            image_size=image_size,
            face_detection=True,
        )

        # Transform
        albu = build_val_transforms(image_size)
        self.transform = SyncedTransform(albu)

        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()

        logger.info(
            f"SafeGuardInference ready | "
            f"device={self.device} | "
            f"threshold={threshold} | "
            f"tta={'on' if tta else 'off'}"
        )

    def _load_model(self, checkpoint_path: str) -> SafeGuardModel:
        logger.info(f"Loading model from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Load config from checkpoint file
        model_config = checkpoint.get("config", {}).get("model", {})
        model = SafeGuardModel(
            feature_dim=model_config.get("efficientnet_rgb", {}).get("feature_dim", 256),
            hidden_dim=model_config.get("fusion", {}).get("hidden_dim", 512),
            num_classes=2,
            pretrained=False,  # Not load pretrained weights for inference
        )

        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(self.device)

        epoch = checkpoint.get("epoch", "?")
        metrics = checkpoint.get("metrics", {})
        logger.info(
            f"Model loaded | epoch={epoch} | "
            + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        return model

    def predict_single(self, image_path: str) -> dict:
        """
        Analyze an image and return:
        
        Returns:
            {
                "image_path": str,
                "prediction": "REAL" | "FAKE",
                "fake_probability": float,
                "real_probability": float,
                "confidence": float,
                "is_fake": bool,
                "threshold": float,
                "inference_time_ms": float,
                "branch_features_norm": dict (nếu return_features=True)
            }
        """
        start_time = time.time()

        # Load image
        try:
            img = Image.open(image_path).convert("RGB")
            img_array = np.array(img)
        except Exception as e:
            return {"error": str(e), "image_path": image_path}

        if self.tta:
            result = self._predict_with_tta(img_array)
        else:
            result = self._predict_once(img_array, return_features=True)

        elapsed_ms = (time.time() - start_time) * 1000
        result["image_path"] = str(image_path)
        result["inference_time_ms"] = round(elapsed_ms, 2)
        result["threshold"] = self.threshold

        return result

    def _predict_once(
        self,
        img_array: np.ndarray,
        return_features: bool = False,
    ) -> dict:
        """Single forward pass."""
        processed = self.preprocessor.process(image_array=img_array)
        rgb_np = processed["rgb"]
        ela_np = processed["ela"]

        # Transform
        rgb_tensor, ela_tensor = self.transform(rgb_np, ela_np)
        rgb_tensor = rgb_tensor.unsqueeze(0).to(self.device)  # (1, 3, H, W)
        ela_tensor = ela_tensor.unsqueeze(0).to(self.device)  # (1, 3, H, W)

        # SRM
        srm_np = extract_srm_noise(rgb_np)
        srm_tensor = torch.from_numpy(srm_np).unsqueeze(0).to(self.device)  # (1, 30, H, W)

        with torch.no_grad():
            output = self.model(
                rgb_tensor, ela_tensor, srm_tensor,
                return_features=return_features,
            )

        probs = output["probs"].squeeze().cpu().numpy()  # [real_prob, fake_prob]
        fake_prob = float(probs[1])
        real_prob = float(probs[0])
        is_fake = fake_prob >= self.threshold
        confidence = fake_prob if is_fake else real_prob

        result = {
            "prediction": "FAKE" if is_fake else "REAL",
            "is_fake": is_fake,
            "fake_probability": round(fake_prob, 6),
            "real_probability": round(real_prob, 6),
            "confidence": round(confidence, 6),
        }

        if return_features and "branch_features" in output:
            # Compute the L2 norm of each branch feature (used for analysis).
            branch_norms = {}
            for k, v in output["branch_features"].items():
                branch_norms[k] = round(float(v.norm().cpu()), 4)
            result["branch_feature_norms"] = branch_norms

        return result

    def _predict_with_tta(self, img_array: np.ndarray) -> dict:
        """
        Test-Time Augmentation: average predictions from multiple augments.
        """
        from src.data.augmentation import build_tta_transforms

        tta_transforms = build_tta_transforms(num_augments=self.tta_num)
        all_probs = []

        processed = self.preprocessor.process(image_array=img_array)
        rgb_np = processed["rgb"]
        ela_np = processed["ela"]
        srm_np = extract_srm_noise(rgb_np)

        for tta_transform in tta_transforms:
            synced = SyncedTransform(tta_transform)
            rgb_t, ela_t = synced(rgb_np, ela_np)
            rgb_t = rgb_t.unsqueeze(0).to(self.device)
            ela_t = ela_t.unsqueeze(0).to(self.device)
            srm_t = torch.from_numpy(srm_np).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(rgb_t, ela_t, srm_t)
            probs = output["probs"].squeeze().cpu().numpy()
            all_probs.append(probs)

        # Average
        avg_probs = np.mean(all_probs, axis=0)
        fake_prob = float(avg_probs[1])
        real_prob = float(avg_probs[0])
        is_fake = fake_prob >= self.threshold

        return {
            "prediction": "FAKE" if is_fake else "REAL",
            "is_fake": is_fake,
            "fake_probability": round(fake_prob, 6),
            "real_probability": round(real_prob, 6),
            "confidence": round(fake_prob if is_fake else real_prob, 6),
            "tta_num": self.tta_num,
        }

    def predict_batch(self, image_paths: list) -> list:
        """Analyze a batch of images."""
        results = []
        for i, path in enumerate(image_paths):
            result = self.predict_single(str(path))
            results.append(result)
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i+1}/{len(image_paths)} images")
        return results


# ─── Main ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SafeGuard AI Inference")
    parser.add_argument("--image",      type=str, default=None)
    parser.add_argument("--image-dir",  type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output",     type=str, default="result.json")
    parser.add_argument("--device",     type=str, default="cuda")
    parser.add_argument("--threshold",  type=float, default=0.5)
    parser.add_argument("--tta",        action="store_true")
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("Provide --image or --image-dir")

    engine = SafeGuardInference(
        checkpoint_path=args.checkpoint,
        device=args.device,
        threshold=args.threshold,
        tta=args.tta,
    )

    if args.image:
        # Single image
        result = engine.predict_single(args.image)
        print(json.dumps(result, indent=2, ensure_ascii=False))

        label_color = "\033[91m" if result.get("is_fake") else "\033[92m"
        print(
            f"\n{label_color}═══════════════════════════════\033[0m\n"
            f"  Result:     {label_color}{result.get('prediction', 'ERROR')}\033[0m\n"
            f"  Fake prob:  {result.get('fake_probability', 0):.4f}\n"
            f"  Confidence: {result.get('confidence', 0):.4f}\n"
            f"  Time:       {result.get('inference_time_ms', 0):.1f}ms\n"
            f"{label_color}═══════════════════════════════\033[0m"
        )

        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        logger.info(f"Result saved: {args.output}")

    else:
        # Batch
        img_dir = Path(args.image_dir)
        image_paths = [
            p for p in img_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
        logger.info(f"Found {len(image_paths)} images in {img_dir}")

        results = engine.predict_batch(image_paths)

        n_fake = sum(1 for r in results if r.get("is_fake"))
        n_real = len(results) - n_fake
        logger.info(f"Results: REAL={n_real} | FAKE={n_fake}")

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "summary": {"total": len(results), "real": n_real, "fake": n_fake},
                "results": results,
            }, f, indent=2, ensure_ascii=False)
        logger.info(f"Batch results saved: {out_path}")


if __name__ == "__main__":
    main()