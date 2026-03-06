import math
from typing import List

import torch
import torch.nn as nn

from configs.default_config import CNNConfig


class BaseCNN(nn.Module):
    """
    Dimension-agnostic CNN base class for face recognition.

    Subclasses MUST define these class-level attributes:
        Conv            : nn.Conv2d  or nn.Conv3d
        BatchNorm       : nn.BatchNorm2d or nn.BatchNorm3d
        MaxPool         : nn.MaxPool2d or nn.MaxPool3d
        AdaptiveAvgPool : nn.AdaptiveAvgPool2d or nn.AdaptiveAvgPool3d

    All architecture decisions are driven by CNNConfig.
    Direct instantiation of BaseCNN is blocked by _validate_class_attrs().
    """

    Conv: type = None
    BatchNorm: type = None
    MaxPool: type = None
    AdaptiveAvgPool: type = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, config: CNNConfig) -> None:
        super().__init__()
        self._validate_class_attrs()
        self.config = config
        self.features: nn.Sequential = self._build_feature_extractor()
        self.pool: nn.Module = self._build_global_pool()
        self.head: nn.Sequential = self._build_head()

    def _validate_class_attrs(self) -> None:
        required = ("Conv", "BatchNorm", "MaxPool", "AdaptiveAvgPool")
        missing = [name for name in required if getattr(self.__class__, name) is None]
        if missing:
            raise TypeError(
                f"{self.__class__.__name__} must define class attributes: {missing}. "
                "Use CNN2D or CNN3D instead of instantiating BaseCNN directly."
            )

    # ------------------------------------------------------------------
    # Block builders
    # ------------------------------------------------------------------

    def _build_feature_extractor(self) -> nn.Sequential:
        blocks: List[nn.Module] = []
        in_ch = self.config.in_channels
        for out_ch, kernel, stride, padding in self.config.conv_blocks:
            blocks.append(self._build_conv_block(in_ch, out_ch, kernel, stride, padding))
            in_ch = out_ch
        return nn.Sequential(*blocks)

    def _build_conv_block(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
    ) -> nn.Sequential:
        layers: List[nn.Module] = [
            self.Conv(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
        ]
        if self.config.batchnorm:
            layers.append(self.BatchNorm(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(self.MaxPool(self.config.pool_kernel_size, stride=self.config.pool_stride))
        return nn.Sequential(*layers)

    def _build_global_pool(self) -> nn.Module:
        return self.AdaptiveAvgPool(self.config.adaptive_pool_output_size)

    def _build_head(self) -> nn.Sequential:
        in_features = self._compute_flattened_size()
        layers: List[nn.Module] = []

        for dim in self.config.fc_dims:
            layers += [
                nn.Linear(in_features, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(self.config.dropout_rate),
            ]
            in_features = dim

        layers.append(nn.Linear(in_features, self.config.embedding_dim))
        return nn.Sequential(*layers)

    def _compute_flattened_size(self) -> int:
        last_out_channels = self.config.conv_blocks[-1][0]
        pool_size = self.config.adaptive_pool_output_size
        spatial = math.prod(pool_size) if isinstance(pool_size, (tuple, list)) else pool_size
        return last_out_channels * spatial

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)      for CNN2D
               (B, C, D, H, W)   for CNN3D
        Returns:
            (B, embedding_dim) embedding tensor
        """
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.head(x)
        return x

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extract face embedding. Alias for forward()."""
        return self.forward(x)

    def initialize_weights(self) -> None:
        """He init for Conv, constant init for BatchNorm, Xavier for Linear."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def freeze_features(self) -> None:
        """Freeze conv backbone — useful for fine-tuning the FC head only."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_features(self) -> None:
        """Unfreeze conv backbone."""
        for param in self.features.parameters():
            param.requires_grad = True

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Return parameter count (trainable only by default)."""
        params = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)

    def __repr__(self) -> str:
        cfg = self.config
        return (
            f"{self.__class__.__name__}("
            f"in_channels={cfg.in_channels}, "
            f"conv_blocks={len(cfg.conv_blocks)}, "
            f"embedding_dim={cfg.embedding_dim}, "
            f"params={self.num_parameters():,})"
        )
