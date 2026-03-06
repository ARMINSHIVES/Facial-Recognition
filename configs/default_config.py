from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class CNNConfig:
    # Each tuple: (out_channels, kernel_size, stride, padding)
    conv_blocks: List[Tuple[int, int, int, int]] = field(
        default_factory=lambda: [(32, 3, 1, 1), (64, 3, 1, 1), (128, 3, 1, 1), (256, 3, 1, 1)]
    )

    pool_kernel_size: int = 2
    pool_stride: int = 2

    # 2D: (H, W) e.g. (4, 4); 3D: (D, H, W) e.g. (2, 4, 4)
    adaptive_pool_output_size: Tuple = (4, 4)

    # FC hidden dims (excluding final embedding layer)
    fc_dims: List[int] = field(default_factory=lambda: [512, 128])

    embedding_dim: int = 128
    dropout_rate: float = 0.5
    batchnorm: bool = True

    # 1=grayscale, 3=RGB, 4=RGBD, etc.
    in_channels: int = 3
