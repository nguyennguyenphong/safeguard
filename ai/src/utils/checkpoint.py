"""
src/utils/checkpoint.py
SafeGuard AI — Checkpoint Manager

Manage saving/loading model checkpoints with:

- Saving the top-k best checkpoints
- Automatically deleting old checkpoints
- Full metadata (epoch, metrics, config)
"""

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.utils.logger import get_logger

logger = get_logger(__name__)


class CheckpointManager:
    """
    Manage checkpoints with a top-k retention mechanism.

    Args:
        checkpoint_dir: Directory to store checkpoints  
        metric_name:    Name of the metric used for comparison (e.g., 'auc_roc')  
        mode:           'max' or 'min' — direction indicating better metric values  
        save_top_k:     Number of best checkpoints to keep
    """

    def __init__(
        self,
        checkpoint_dir: str,
        metric_name: str = "auc_roc",
        mode: str = "max",
        save_top_k: int = 3,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metric_name = metric_name
        self.mode = mode
        self.save_top_k = save_top_k

        # List of (metric_value, filepath)
        self._saved: List[Tuple[float, Path]] = []

        # Checkpoint history
        self._history_path = self.checkpoint_dir / "checkpoint_history.json"
        self._load_history()

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        epoch: int,
        metrics: Dict[str, float],
        config: Optional[Dict] = None,
        extra: Optional[Dict] = None,
    ) -> Tuple[Path, bool]:
        """
        Save a checkpoint and manage the top-k checkpoints.

        Returns:
            (filepath, is_best): the saved file path and whether it is the best checkpoint.
        """
        metric_val = metrics.get(self.metric_name, 0.0)

        # Build file
        fname = (
            f"epoch_{epoch:03d}"
            f"_{self.metric_name}_{metric_val:.4f}.pt"
        )
        fpath = self.checkpoint_dir / fname

        # Build state dict
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "metrics": metrics,
            "config": config or {},
            "extra": extra or {},
        }

        torch.save(state, fpath)
        logger.info(f"Checkpoint saved -> {fpath.name}")

        # Check is_best
        is_best = self._is_best(metric_val)

        # Save checkpoint best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            shutil.copy2(fpath, best_path)
            logger.info(f"★ NEW BEST ({self.metric_name}={metric_val:.4f}) -> best_model.pt")

        # Save history
        self._saved.append((metric_val, fpath))
        self._prune_checkpoints()
        self._save_history()

        return fpath, is_best

    def load(
        self,
        model: nn.Module,
        checkpoint_path: Optional[str] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: str = "cpu",
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load a checkpoint into the model (and optionally the optimizer/scheduler).

        Args:
            checkpoint_path: None = load best_model.pt  
            strict:          Strict state dict loading

        Returns:
            Dict containing epoch, metrics, and other information.
        """
        if checkpoint_path is None:
            checkpoint_path = str(self.checkpoint_dir / "best_model.pt")

        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        logger.info(f"Loading checkpoint: {path.name}")
        state = torch.load(path, map_location=device)

        model.load_state_dict(state["model_state_dict"], strict=strict)

        if optimizer and "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])

        if scheduler and state.get("scheduler_state_dict"):
            scheduler.load_state_dict(state["scheduler_state_dict"])

        epoch = state.get("epoch", 0)
        metrics = state.get("metrics", {})
        logger.info(
            f"Loaded epoch {epoch} | "
            + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        )

        return {
            "epoch": epoch,
            "metrics": metrics,
            "config": state.get("config", {}),
            "extra": state.get("extra", {}),
        }

    def _is_best(self, metric_val: float) -> bool:
        if not self._saved:
            return True
        best_val = max(v for v, _ in self._saved) if self.mode == "max" \
                   else min(v for v, _ in self._saved)
        return metric_val > best_val if self.mode == "max" else metric_val < best_val

    def _prune_checkpoints(self) -> None:
        """Delete the worst checkpoint if the number exceeds top-k."""
        if len(self._saved) <= self.save_top_k:
            return

        # Sort: [metric_val, filepath] by metric
        reverse = self.mode == "max"
        self._saved.sort(key=lambda x: x[0], reverse=reverse)

        # Delete checkpoints that are outside the top-k.
        to_remove = self._saved[self.save_top_k:]
        self._saved = self._saved[:self.save_top_k]

        for _, fpath in to_remove:
            if fpath.exists():
                fpath.unlink()
                logger.info(f"Pruned checkpoint: {fpath.name}")

    def _save_history(self) -> None:
        history = [
            {"metric_value": v, "filepath": str(p)}
            for v, p in self._saved
        ]
        with open(self._history_path, "w") as f:
            json.dump({"metric": self.metric_name, "checkpoints": history}, f, indent=2)

    def _load_history(self) -> None:
        if not self._history_path.exists():
            return
        try:
            with open(self._history_path) as f:
                data = json.load(f)
            for item in data.get("checkpoints", []):
                p = Path(item["filepath"])
                if p.exists():
                    self._saved.append((item["metric_value"], p))
            logger.info(f"Loaded checkpoint history: {len(self._saved)} entries")
        except Exception as e:
            logger.warning(f"Could not load checkpoint history: {e}")