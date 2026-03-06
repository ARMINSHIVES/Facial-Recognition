import torch.nn as nn

from models.base_cnn import BaseCNN


class CNN3D(BaseCNN):
    """
    3D CNN for face recognition from video volumes or depth sequences.
    Input tensor shape: (B, C, D, H, W)

    Config note: adaptive_pool_output_size must be a 3-tuple, e.g. (2, 4, 4).

    Example:
        from configs.default_config import CNNConfig
        cfg = CNNConfig(in_channels=3, embedding_dim=128, adaptive_pool_output_size=(2, 4, 4))
        model = CNN3D(cfg)
        model.initialize_weights()
    """

    Conv = nn.Conv3d
    BatchNorm = nn.BatchNorm3d
    MaxPool = nn.MaxPool3d
    AdaptiveAvgPool = nn.AdaptiveAvgPool3d
