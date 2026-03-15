"""
src/training/losses.py
SafeGuard AI — Loss Functions

Supports:

- FocalLoss: Reduces the weight of easy examples, focusing on hard examples
- LabelSmoothingCE: Cross entropy with label smoothing
- CombinedLoss: Combination of Focal + BCE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss cho binary/multi-class classification.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Advantages for deepfake detection:
    - Datasets are often imbalanced (real >> fake or vice versa)
    - Hard examples (fake images that are difficult to distinguish) are given higher weight

    Args:
        alpha:   Weighting factor (0.25 commonly used for the foreground class)  
        gamma:   Focusing parameter (2.0 commonly used)  
        reduction: 'mean' | 'sum' | 'none'  
        label_smoothing: Label smoothing epsilon  
        num_classes: Number of classes (2 for real/fake)
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
        label_smoothing: float = 0.1,
        num_classes: int = 2,
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        self.num_classes = num_classes
        self.register_buffer("weight", weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits:  (B, num_classes) — raw logits
            targets: (B,) — integer class labels
            
        Returns:
            loss: scalar tensor
        """
        # Label smoothing
        if self.label_smoothing > 0:
            targets_one_hot = F.one_hot(targets, self.num_classes).float()
            targets_smooth = targets_one_hot * (1 - self.label_smoothing) \
                           + self.label_smoothing / self.num_classes
        else:
            targets_smooth = F.one_hot(targets, self.num_classes).float()

        # Log softmax and CE
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Focal weighting: (1 - p_t)^gamma
        focal_weight = (1.0 - probs).pow(self.gamma)

        # Alpha weighting
        # alpha for positive class, (1-alpha) for negative class
        alpha_t = torch.where(
            targets == 1,
            torch.tensor(self.alpha, device=logits.device),
            torch.tensor(1.0 - self.alpha, device=logits.device),
        )  # (B,)

        # Compute focal loss
        focal_weight_per_class = focal_weight * targets_smooth
        loss = -alpha_t.unsqueeze(1) * focal_weight_per_class * log_probs

        # Class weight if provided
        if self.weight is not None:
            loss = loss * self.weight.unsqueeze(0)

        loss = loss.sum(dim=1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross Entropy with label smoothing."""

    def __init__(self, smoothing: float = 0.1, num_classes: int = 2):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, self.num_classes).float()
        targets_smooth = (
            targets_one_hot * (1 - self.smoothing)
            + self.smoothing / self.num_classes
        )
        loss = -(targets_smooth * log_probs).sum(dim=1)
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    Combine Focal Loss + BCE with weighting.
    Helps stabilize training when the dataset is complex.
    """

    def __init__(
        self,
        focal_weight: float = 0.7,
        bce_weight: float = 0.3,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        num_classes: int = 2,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.bce_weight = bce_weight

        self.focal = FocalLoss(
            alpha=focal_alpha,
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
            num_classes=num_classes,
            weight=class_weights,
        )
        self.bce = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        focal_loss = self.focal(logits, targets)
        bce_loss = self.bce(logits, targets)
        return self.focal_weight * focal_loss + self.bce_weight * bce_loss


def build_loss(
    loss_name: str = "FocalLoss",
    alpha: float = 0.25,
    gamma: float = 2.0,
    label_smoothing: float = 0.1,
    num_classes: int = 2,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    """
    Factory function to build loss from config.
    
    Args:
        loss_name: 'FocalLoss' | 'CrossEntropy' | 'Combined'
    """
    if loss_name == "FocalLoss":
        return FocalLoss(
            alpha=alpha,
            gamma=gamma,
            label_smoothing=label_smoothing,
            num_classes=num_classes,
            weight=class_weights,
        )
    elif loss_name == "CrossEntropy":
        return LabelSmoothingCrossEntropy(
            smoothing=label_smoothing,
            num_classes=num_classes,
        )
    elif loss_name == "Combined":
        return CombinedLoss(
            focal_alpha=alpha,
            focal_gamma=gamma,
            label_smoothing=label_smoothing,
            num_classes=num_classes,
            class_weights=class_weights,
        )
    else:
        raise ValueError(f"Unknown loss: {loss_name}. Choose: FocalLoss, CrossEntropy, Combined")