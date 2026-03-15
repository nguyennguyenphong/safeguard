"""
src/training/metrics.py
SafeGuard AI — Evaluation Metrics

Compute all metrics after each epoch:
  - Accuracy
  - AUC-ROC
  - F1-Score (macro & binary)
  - Precision & Recall
  - Average Precision (AP / mAP)
  - Confusion Matrix
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

try:
    from sklearn.metrics import (
        accuracy_score,
        roc_auc_score,
        f1_score,
        precision_score,
        recall_score,
        average_precision_score,
        confusion_matrix,
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MetricResult:
    """Container for all metrics of an epoch."""
    loss:      float = 0.0
    accuracy:  float = 0.0
    auc_roc:   float = 0.0
    f1:        float = 0.0
    precision: float = 0.0
    recall:    float = 0.0
    ap:        float = 0.0
    confusion_matrix: Optional[np.ndarray] = None
    threshold: float = 0.5

    def to_dict(self) -> Dict[str, float]:
        return {
            "loss":      round(self.loss, 6),
            "accuracy":  round(self.accuracy, 6),
            "auc_roc":   round(self.auc_roc, 6),
            "f1":        round(self.f1, 6),
            "precision": round(self.precision, 6),
            "recall":    round(self.recall, 6),
            "ap":        round(self.ap, 6),
        }

    def summary(self, prefix: str = "") -> str:
        p = f"[{prefix}] " if prefix else ""
        return (
            f"{p}loss={self.loss:.4f} | "
            f"acc={self.accuracy:.4f} | "
            f"auc={self.auc_roc:.4f} | "
            f"f1={self.f1:.4f} | "
            f"prec={self.precision:.4f} | "
            f"rec={self.recall:.4f}"
        )


class MetricsAccumulator:
    """
    Accumulate predictions across multiple batches and compute metrics at the end of the epoch.
    
    Usage:
        acc = MetricsAccumulator()
        for batch in dataloader:
            output = model(batch)
            acc.update(output['probs'], batch['label'], batch_loss)
        
        metrics = acc.compute()
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._reset()

    def _reset(self) -> None:
        self._all_probs:   List[np.ndarray] = []   # fake class probability
        self._all_preds:   List[np.ndarray] = []   # predicted labels
        self._all_targets: List[np.ndarray] = []   # ground truth labels
        self._total_loss:  float = 0.0
        self._num_batches: int = 0

    def update(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        loss: float = 0.0,
    ) -> None:
        """
        Args:
            probs:   (B, num_classes) softmax probabilities
            targets: (B,) integer labels
            loss:    batch loss value
        """
        # Get probability of class 1 (fake)
        if probs.ndim == 2:
            fake_prob = probs[:, 1].detach().cpu().numpy()
        else:
            fake_prob = probs.detach().cpu().numpy()

        pred = (fake_prob >= self.threshold).astype(int)
        target_np = targets.detach().cpu().numpy()

        self._all_probs.append(fake_prob)
        self._all_preds.append(pred)
        self._all_targets.append(target_np)
        self._total_loss += loss
        self._num_batches += 1

    def compute(self) -> MetricResult:
        """
        Compute all metrics from the accumulated data.
        
        Returns:
            MetricResult containing metrics.
        """
        if not self._all_probs:
            return MetricResult()

        probs   = np.concatenate(self._all_probs)
        preds   = np.concatenate(self._all_preds)
        targets = np.concatenate(self._all_targets)

        avg_loss = self._total_loss / max(self._num_batches, 1)

        if not SKLEARN_AVAILABLE:
            logger.warning("sklearn not available, computing basic accuracy only")
            acc = float((preds == targets).mean())
            return MetricResult(loss=avg_loss, accuracy=acc)

        # Accuracy
        acc = accuracy_score(targets, preds)

        # AUC-ROC (>= 2 classes)
        n_unique = len(np.unique(targets))
        if n_unique >= 2:
            try:
                auc = roc_auc_score(targets, probs)
            except ValueError:
                auc = 0.5
        else:
            auc = 0.5
            logger.warning("Only one class in batch, AUC set to 0.5")

        # F1, Precision, Recall
        f1   = f1_score(targets, preds, average="binary", zero_division=0)
        prec = precision_score(targets, preds, average="binary", zero_division=0)
        rec  = recall_score(targets, preds, average="binary", zero_division=0)

        # Average Precision
        try:
            ap = average_precision_score(targets, probs)
        except ValueError:
            ap = 0.0

        # Confusion matrix
        cm = confusion_matrix(targets, preds, labels=[0, 1])

        # Reset then compute
        result = MetricResult(
            loss=avg_loss,
            accuracy=float(acc),
            auc_roc=float(auc),
            f1=float(f1),
            precision=float(prec),
            recall=float(rec),
            ap=float(ap),
            confusion_matrix=cm,
            threshold=self.threshold,
        )
        self._reset()
        return result


def find_optimal_threshold(
    probs: np.ndarray,
    targets: np.ndarray,
    metric: str = "f1",
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Find the optimal threshold that maximizes the specified metric.

    Args:
        probs:      Fake class probabilities (N,)  
        targets:    Ground truth labels (N,)  
        metric:     'f1' | 'accuracy'  
        thresholds: List of thresholds to try (None = auto)
            
        Returns:
            (best_threshold, best_metric_value)
    """
    if thresholds is None:
        thresholds = np.linspace(0.1, 0.9, 81)

    best_thresh = 0.5
    best_val = 0.0

    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        if metric == "f1":
            val = f1_score(targets, preds, average="binary", zero_division=0)
        else:
            val = accuracy_score(targets, preds)

        if val > best_val:
            best_val = val
            best_thresh = thresh

    return float(best_thresh), float(best_val)