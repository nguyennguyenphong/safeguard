"""
src/models/safeguard_model.py
SafeGuard AI — Main Fusion Model

Combine 4 branches:

1. EfficientNet-B2 (RGB)     -> local texture & content features
2. EfficientNet-B2 (ELA)     -> JPEG compression artifacts
3. Swin Transformer-Tiny     -> global patterns & inconsistencies
4. SRM-Noise CNN             -> forensic noise analysis

Fusion strategy: Cross-branch Attention -> MLP Classifier

Total input features: 4 × 256 = 1024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from src.models.efficientnet_branch import DualEfficientNetBranch
from src.models.swin_branch import SwinBranch
from src.models.srm_branch import SRMNoiseCNN
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─── Attention Fusion Module ──────────────────────────────

class CrossBranchAttentionFusion(nn.Module):
    """
    Cross-branch attention to fuse 4 feature vectors.

    Each branch feature is used as a query to attend to
    the other branches, enabling the model to learn cross-modal dependencies.
    
    Input:  List of (B, feature_dim) tensors, length N
    Output: (B, hidden_dim)
    """

    def __init__(
        self,
        num_branches: int = 4,
        feature_dim: int = 256,
        num_heads: int = 4,
        hidden_dim: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_branches = num_branches
        self.feature_dim = feature_dim

        # Multi-head cross attention
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Per-branch projection (normalize before attention)
        self.branch_norms = nn.ModuleList(
            [nn.LayerNorm(feature_dim) for _ in range(num_branches)]
        )

        # Post-attention aggregation
        self.pool_proj = nn.Sequential(
            nn.Linear(num_branches * feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learnable branch importance weights
        self.branch_weights = nn.Parameter(
            torch.ones(num_branches) / num_branches
        )

    def forward(self, features: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        Args:
            features: Tuple of N tensors, each (B, feature_dim)
            
        Returns:
            fused: (B, hidden_dim)
        """
        B = features[0].size(0)

        # Normalize each branch
        normed = [
            self.branch_norms[i](f)
            for i, f in enumerate(features)
        ]

        # Stack normalized sequence: (B, N, feature_dim)
        seq = torch.stack(normed, dim=1)

        # Self-attention across branches
        attended, _ = self.attention(seq, seq, seq)  # (B, N, feature_dim)

        # Weighted sum by branch importance
        weights = F.softmax(self.branch_weights, dim=0)  # (N,)
        weighted = attended * weights.view(1, -1, 1)      # (B, N, feature_dim)

        # Concatenate all branches: (B, N*feature_dim)
        fused = weighted.reshape(B, -1)

        # Final projection
        out = self.pool_proj(fused)  # (B, hidden_dim)
        return out


class SimpleConcatFusion(nn.Module):
    """Fusion strategy: concat + MLP."""

    def __init__(
        self,
        num_branches: int = 4,
        feature_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(num_branches * feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, features: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        fused = torch.cat(features, dim=1)
        return self.proj(fused)


# ─── Classifier Head ──────────────────────────────────────

class ClassifierHead(nn.Module):
    """MLP classifier head."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# ─── Main Model ───────────────────────────────────────────

class SafeGuardModel(nn.Module):
    """
    SafeGuard AI — Multi-Branch Deepfake Detection Model
    
    4 branches:

    - efficientnet_rgb: EfficientNet-B2 on RGB images  
    - efficientnet_ela: EfficientNet-B2 on ELA images  
    - swin:             Swin Transformer-Tiny on RGB images  
    - srm_cnn:          SRM-Noise CNN on 30 forensic channels  

    Fusion: Cross-branch attention -> MLP classifier

    Args:
        feature_dim:  Feature dimension for each branch (default 256)  
        hidden_dim:   Fusion hidden dimension (default 512)  
        num_classes:  Number of output classes (2 for real/fake)  
        dropout:      Dropout rate  
        fusion:       'attention' or 'concat'  
        pretrained:   Load pretrained backbone weights
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 512,
        num_classes: int = 2,
        dropout: float = 0.4,
        fusion: str = "attention",
        pretrained: bool = True,
        efficientnet_backbone: str = "efficientnet_b2",
        swin_backbone: str = "swin_tiny_patch4_window7_224",
        num_srm_filters: int = 30,
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.num_branches = 4

        # ── Branch 1 & 2: EfficientNet-B2 (RGB + ELA) ────
        self.dual_efficientnet = DualEfficientNetBranch(
            backbone=efficientnet_backbone,
            pretrained=pretrained,
            feature_dim=feature_dim,
            dropout=dropout * 0.75,
            share_weights=False,
        )

        # ── Branch 3: Swin Transformer-Tiny ──────────────
        self.swin = SwinBranch(
            backbone=swin_backbone,
            pretrained=pretrained,
            feature_dim=feature_dim,
            dropout=dropout * 0.75,
        )

        # ── Branch 4: SRM-Noise CNN ───────────────────────
        self.srm_cnn = SRMNoiseCNN(
            num_srm_filters=num_srm_filters,
            feature_dim=feature_dim,
            dropout=dropout * 0.75,
        )

        # ── Fusion ────────────────────────────────────────
        if fusion == "attention":
            self.fusion = CrossBranchAttentionFusion(
                num_branches=self.num_branches,
                feature_dim=feature_dim,
                num_heads=4,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
        else:
            self.fusion = SimpleConcatFusion(
                num_branches=self.num_branches,
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )

        # ── Classifier ────────────────────────────────────
        self.classifier = ClassifierHead(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim // 2,
            num_classes=num_classes,
            dropout=dropout,
        )

        logger.info(f"SafeGuardModel initialized | "
                    f"feature_dim={feature_dim} | "
                    f"fusion={fusion} | "
                    f"params={self.count_parameters():,}")

    def forward(
        self,
        rgb: torch.Tensor,
        ela: torch.Tensor,
        srm: torch.Tensor,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the 4 branches and fusion.

        Args:
            rgb:             (B, 3, H, W) — RGB image  
            ela:             (B, 3, H, W) — ELA image  
            srm:             (B, 30, H, W) — SRM noise maps  
            return_features: Return features before the classifier (used for visualization)  
            
        Returns:
            {
                "logits":    (B, num_classes) — raw logits  
                "probs":     (B, num_classes) — softmax probabilities  
                "pred":      (B,) — predicted class (0=real, 1=fake)  
                "features":  (B, hidden_dim) [if return_features=True]  
                "branch_features": dict [if return_features=True]  
            }
        """
        # ── Branch forward ────────────────────────────────
        rgb_feat, ela_feat = self.dual_efficientnet(rgb, ela)
        swin_feat = self.swin(rgb)          # Swin on original RGB
        srm_feat = self.srm_cnn(srm)

        # ── Fusion ────────────────────────────────────────
        fused = self.fusion((rgb_feat, ela_feat, swin_feat, srm_feat))

        # ── Classification ────────────────────────────────
        logits = self.classifier(fused)     # (B, num_classes)
        probs = F.softmax(logits, dim=1)    # (B, num_classes)
        pred = torch.argmax(probs, dim=1)   # (B,)

        output = {
            "logits": logits,
            "probs":  probs,
            "pred":   pred,
        }

        if return_features:
            output["features"] = fused
            output["branch_features"] = {
                "rgb":  rgb_feat,
                "ela":  ela_feat,
                "swin": swin_feat,
                "srm":  srm_feat,
            }

        return output

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_branch_params(self) -> Dict[str, int]:
        """
        Returns the number of trainable parameters for each branch.
        """
        return {
            "efficientnet_rgb": sum(
                p.numel() for p in self.dual_efficientnet.rgb_branch.parameters()
                if p.requires_grad
            ),
            "efficientnet_ela": sum(
                p.numel() for p in self.dual_efficientnet.ela_branch.parameters()
                if p.requires_grad
            ),
            "swin": sum(
                p.numel() for p in self.swin.parameters() if p.requires_grad
            ),
            "srm_cnn": sum(
                p.numel() for p in self.srm_cnn.parameters() if p.requires_grad
            ),
            "fusion": sum(
                p.numel() for p in self.fusion.parameters() if p.requires_grad
            ),
            "classifier": sum(
                p.numel() for p in self.classifier.parameters() if p.requires_grad
            ),
        }


# ─── Quick test ───────────────────────────────────────────
if __name__ == "__main__":
    model = SafeGuardModel(pretrained=False, fusion="attention")

    B = 2
    rgb  = torch.randn(B, 3, 224, 224)
    ela  = torch.randn(B, 3, 224, 224)
    srm  = torch.randn(B, 30, 224, 224)

    output = model(rgb, ela, srm, return_features=True)

    print(f"\n{'='*50}")
    print("SafeGuardModel Forward Test")
    print(f"{'='*50}")
    print(f"logits:   {output['logits'].shape}")
    print(f"probs:    {output['probs'].shape}")
    print(f"pred:     {output['pred'].shape}")
    print(f"features: {output['features'].shape}")
    print(f"\nBranch params:")
    for name, count in model.get_branch_params().items():
        print(f"  {name:<22}: {count:>10,}")
    print(f"  {'TOTAL':<22}: {model.count_parameters():>10,}")