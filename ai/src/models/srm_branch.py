"""
src/models/srm_branch.py
SafeGuard AI — SRM-Noise CNN Branch

A CNN specialized for processing 30 SRM noise feature maps.
Lightweight but effective architecture:
    Input: (B, 30, 224, 224)
    Output: (B, feature_dim)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ConvBnReLU(nn.Module):
    """Convolution + BatchNorm + ReLU block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


class SRMResBlock(nn.Module):
    """Residual block with SE attention."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvBnReLU(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.se = SEBlock(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.se(out)
        return self.relu(out + residual)


class SRMNoiseCNN(nn.Module):
    """
    CNN for processing SRM noise feature maps.

    Architecture:
        (B, 30, 224, 224)
        -> Conv 30->32 (stride 2)   -> (B, 32, 112, 112)
        -> ResBlock(32) x2
        -> Conv 32->64 (stride 2)   -> (B, 64, 56, 56)
        -> ResBlock(64) x2
        -> Conv 64->128 (stride 2)  -> (B, 128, 28, 28)
        -> ResBlock(128) x2
        -> Conv 128->256 (stride 2) -> (B, 256, 14, 14)
        -> ResBlock(256) x1
        -> GlobalAvgPool           -> (B, 256)
        -> Linear -> (B, feature_dim)

    Args:
        num_srm_filters: Number of input SRM filter channels (default 30)  
        channels:        List of channel sizes across the stages  
        feature_dim:     Output feature dimension  
        dropout:         Dropout before the final FC layer
    """

    def __init__(
        self,
        num_srm_filters: int = 30,
        channels: List[int] = None,
        feature_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()

        if channels is None:
            channels = [32, 64, 128, 256]

        # Stage 0: Initial conv
        self.stem = ConvBnReLU(num_srm_filters, channels[0], kernel=3, stride=2, padding=1)

        # Stage 1
        self.stage1 = nn.Sequential(
            SRMResBlock(channels[0]),
            SRMResBlock(channels[0]),
        )
        self.down1 = ConvBnReLU(channels[0], channels[1], kernel=3, stride=2, padding=1)

        # Stage 2
        self.stage2 = nn.Sequential(
            SRMResBlock(channels[1]),
            SRMResBlock(channels[1]),
        )
        self.down2 = ConvBnReLU(channels[1], channels[2], kernel=3, stride=2, padding=1)

        # Stage 3
        self.stage3 = nn.Sequential(
            SRMResBlock(channels[2]),
            SRMResBlock(channels[2]),
        )
        self.down3 = ConvBnReLU(channels[2], channels[3], kernel=3, stride=2, padding=1)

        # Stage 4 (final)
        self.stage4 = SRMResBlock(channels[3])

        # Global pooling + projection
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=dropout)
        self.proj = nn.Sequential(
            nn.Linear(channels[3], feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
        )

        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 30, H, W) SRM noise tensor
            
        Returns:
            features: (B, feature_dim)
        """
        x = self.stem(x)

        x = self.stage1(x)
        x = self.down1(x)

        x = self.stage2(x)
        x = self.down2(x)

        x = self.stage3(x)
        x = self.down3(x)

        x = self.stage4(x)

        x = self.pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.proj(x)

        return x

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Quick test ───────────────────────────────────────────
if __name__ == "__main__":
    model = SRMNoiseCNN(num_srm_filters=30, feature_dim=256)
    dummy = torch.randn(4, 30, 224, 224)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    print(f"Params: {model.count_parameters():,}")