"""
src/models/efficientnet_branch.py
SafeGuard AI — EfficientNet-B2 Branch

Two EfficientNet-B2 branches:

- Branch 1: Processes the RGB image -> local texture features
- Branch 2: Processes the ELA image -> compression artifact features

Both use the same architecture but separate weights
to learn domain-specific features.
"""

import torch
import torch.nn as nn
from typing import Optional

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class EfficientNetBranch(nn.Module):
    """
    EfficientNet-B2 branch with a projection head.

    Architecture:
        EfficientNet-B2 (backbone)
        -> Global Average Pooling  -> (B, 1408)
        -> Dropout
        -> Linear projection      -> (B, feature_dim)
        -> LayerNorm + ReLU

    Args:
        backbone:      Model name in timm (default: 'efficientnet_b2')  
        pretrained:    Load ImageNet pretrained weights  
        feature_dim:   Output feature dimension  
        dropout:       Dropout rate before projection  
        freeze_layers: Number of initial layers to freeze (0 = train all)  
        in_channels:   Number of input channels (3 for RGB/ELA)
    """

    # EfficientNet-B2 output features from backbone
    BACKBONE_OUT_FEATURES = {
        "efficientnet_b0": 1280,
        "efficientnet_b1": 1280,
        "efficientnet_b2": 1408,
        "efficientnet_b3": 1536,
        "efficientnet_b4": 1792,
    }

    def __init__(
        self,
        backbone: str = "efficientnet_b2",
        pretrained: bool = True,
        feature_dim: int = 256,
        dropout: float = 0.3,
        freeze_layers: int = 0,
        in_channels: int = 3,
    ):
        super().__init__()

        if not TIMM_AVAILABLE:
            raise ImportError("timm not installed: pip install timm")

        # Load backbone (remove classifier head)
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,          # Remove classifier head
            global_pool="avg",      # Global average pooling
            in_chans=in_channels,
        )

        backbone_dim = self.BACKBONE_OUT_FEATURES.get(backbone, 1408)

        # Projection head
        self.dropout = nn.Dropout(p=dropout)
        self.proj = nn.Sequential(
            nn.Linear(backbone_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
        )

        # Freeze initial layers of backbone (if freeze_layers > 0)
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)

        self._feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) image tensor (RGB or ELA)
            
        Returns:
            features: (B, feature_dim)
        """
        # Backbone features
        features = self.backbone(x)             # (B, backbone_dim)
        features = self.dropout(features)
        features = self.proj(features)          # (B, feature_dim)
        return features

    def _freeze_layers(self, num_layers: int) -> None:
        """Freeze `num_layers` blocks of backbone."""
        children = list(self.backbone.children())
        freeze_target = children[:num_layers]
        for layer in freeze_target:
            for param in layer.parameters():
                param.requires_grad = False

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


class DualEfficientNetBranch(nn.Module):
    """
    Wrapper containing two EfficientNet branches: RGB and ELA.
    Each branch has independent weights.

    Backbone weights can be shared (share_weights=True) to
    reduce the number of parameters, or kept separate (share_weights=False)
    so each branch can learn different features.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b2",
        pretrained: bool = True,
        feature_dim: int = 256,
        dropout: float = 0.3,
        freeze_layers: int = 0,
        share_weights: bool = False,
    ):
        super().__init__()

        self.rgb_branch = EfficientNetBranch(
            backbone=backbone,
            pretrained=pretrained,
            feature_dim=feature_dim,
            dropout=dropout,
            freeze_layers=freeze_layers,
        )

        if share_weights:
            # Share backbone weights, only projection head is different
            self.ela_branch = EfficientNetBranch(
                backbone=backbone,
                pretrained=False,       # Not reload weights
                feature_dim=feature_dim,
                dropout=dropout,
                freeze_layers=freeze_layers,
            )
            # Share backbone
            self.ela_branch.backbone = self.rgb_branch.backbone
        else:
            # Keep backbone weights separate
            self.ela_branch = EfficientNetBranch(
                backbone=backbone,
                pretrained=pretrained,
                feature_dim=feature_dim,
                dropout=dropout,
                freeze_layers=freeze_layers,
            )

    def forward(
        self,
        rgb: torch.Tensor,
        ela: torch.Tensor,
    ) -> tuple:
        """
        Returns:
            (rgb_features, ela_features): (B, feature_dim), both (B, feature_dim)
        """
        rgb_feat = self.rgb_branch(rgb)
        ela_feat = self.ela_branch(ela)
        return rgb_feat, ela_feat


# ─── Quick test ───────────────────────────────────────────
if __name__ == "__main__":
    branch = EfficientNetBranch(pretrained=False, feature_dim=256)
    dummy = torch.randn(2, 3, 224, 224)
    out = branch(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    print(f"Params: {branch.count_parameters()}")