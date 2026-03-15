"""
src/models/swin_branch.py
SafeGuard AI — Swin Transformer-Tiny Branch

Swin Transformer captures global patterns and long-range dependencies that CNNs cannot handle.

It is especially useful for detecting inconsistencies in:

- Lighting and shadows
- Texture consistency
- Frequency domain artifacts
"""

import torch
import torch.nn as nn
from typing import Optional

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class SwinBranch(nn.Module):
    """
    Swin Transformer-Tiny branch với projection head.
    
    Architecture:
        Swin-T backbone (7x7 window attention)
        -> Global Average Pooling  -> (B, 768)
        -> Dropout
        -> Linear projection      -> (B, feature_dim)
        -> LayerNorm + GELU
    
    Swin-T output dim: 768
    Swin-S output dim: 768
    Swin-B output dim: 1024
    
    Args:
        backbone:     timm model name
        pretrained:   Load ImageNet-1k pretrained weights
        feature_dim:  Output feature dimension
        dropout:      Dropout rate
        freeze_layers: The number of stages need to freeze
        img_size:     Input image size (default 224)
    """

    BACKBONE_OUT_FEATURES = {
        "swin_tiny_patch4_window7_224":  768,
        "swin_small_patch4_window7_224": 768,
        "swin_base_patch4_window7_224":  1024,
        "swin_base_patch4_window12_384": 1024,
    }

    def __init__(
        self,
        backbone: str = "swin_tiny_patch4_window7_224",
        pretrained: bool = True,
        feature_dim: int = 256,
        dropout: float = 0.3,
        freeze_layers: int = 0,
        img_size: int = 224,
    ):
        super().__init__()

        if not TIMM_AVAILABLE:
            raise ImportError("timm not installed: pip install timm")

        # Load backbone
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,       # Remove classifier
            global_pool="avg",
            img_size=img_size,
        )

        backbone_dim = self.BACKBONE_OUT_FEATURES.get(backbone, 768)

        # Projection head with GELU (generalized transformer)
        self.dropout = nn.Dropout(p=dropout)
        self.proj = nn.Sequential(
            nn.Linear(backbone_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

        # Freeze layers
        if freeze_layers > 0:
            self._freeze_stages(freeze_layers)

        self._feature_dim = feature_dim
        self._backbone_name = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) RGB image tensor
            
        Returns:
            features: (B, feature_dim)
        """
        features = self.backbone(x)      # (B, 768)
        features = self.dropout(features)
        features = self.proj(features)   # (B, feature_dim)
        return features

    def _freeze_stages(self, num_stages: int) -> None:
        """
        Freeze num_stages stages needed to train Swin Transformer.
        Swin-T có 4 stages.
        """
        # Freeze patch embed
        if hasattr(self.backbone, "patch_embed"):
            for param in self.backbone.patch_embed.parameters():
                param.requires_grad = False

        # Freeze stages
        if hasattr(self.backbone, "layers"):
            for i, stage in enumerate(self.backbone.layers):
                if i < num_stages:
                    for param in stage.parameters():
                        param.requires_grad = False

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "backbone": self._backbone_name,
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }

    def get_attention_maps(self, x: torch.Tensor) -> Optional[list]:
        """
        Extract attention maps from Swin blocks (optional, for visualization).
        Only available for Swin-T.
        """
        # Swin in timm does not expose attention maps directly  
        # Hooks are needed if you want to visualize them
        return None


# ─── Quick test ───────────────────────────────────────────
if __name__ == "__main__":
    model = SwinBranch(
        backbone="swin_tiny_patch4_window7_224",
        pretrained=False,
        feature_dim=256,
    )
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    print(f"Params: {model.count_parameters()}")