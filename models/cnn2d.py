import torch.nn as nn

from models.base_cnn import BaseCNN


class CNN2D(BaseCNN):
    """
    2D CNN for face recognition from still images.
    Input tensor shape: (B, C, H, W)

    Example:
        from configs.default_config import CNNConfig
        cfg = CNNConfig(in_channels=3, embedding_dim=128)
        model = CNN2D(cfg)
        model.initialize_weights()
    """

    Conv = nn.Conv2d
    BatchNorm = nn.BatchNorm2d
    MaxPool = nn.MaxPool2d
    AdaptiveAvgPool = nn.AdaptiveAvgPool2d
