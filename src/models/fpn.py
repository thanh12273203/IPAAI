from typing import List, Tuple

import torch.nn.functional as F
from torch import Tensor, nn


class FPN(nn.Module):
    """
    Fuse ResNet C4/C5 into P4/P5/P6 at strides 16, 32, and 64.

    Parameters
    ----------
    model_dim : int
        Shared output channel dimension.
    in_channels : Tuple[int, int]
        Backbone C4/C5 widths: `(256, 512)` for R18 or `(1024, 2048)` for R50.

    Notes
    -----
    Inputs are C4/C5 `[N, C, H, W]` with configured backbone channels.
    Nearest-neighbor top-down interpolation uses the exact C4 spatial size,
    including odd image sizes. P6 is a learned stride-two convolution on P5.

    .. References::
    Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, and Serge Belongie.
    [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144).
    In *2017 IEEE conference on computer vision and pattern recognition (CVPR)*, pages 936-944. Ieee, 2017
    """

    def __init__(self, model_dim: int = 128, in_channels: Tuple[int, int] = (256, 512)) -> None:
        super().__init__()
        if type(model_dim) is not int or model_dim < 1:
            raise ValueError("`model_dim` must be a positive integer.")
        if len(in_channels) != 2 or any(type(value) is not int or value < 1 for value in in_channels):
            raise ValueError("FPN requires two positive backbone channel counts.")

        self.in_channels = tuple(in_channels)
        self.lateral4 = nn.Conv2d(self.in_channels[0], model_dim, 1)
        self.lateral5 = nn.Conv2d(self.in_channels[1], model_dim, 1)
        self.output4 = nn.Conv2d(model_dim, model_dim, 3, padding=1)
        self.output5 = nn.Conv2d(model_dim, model_dim, 3, padding=1)
        self.output6 = nn.Conv2d(model_dim, model_dim, 3, stride=2, padding=1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, features: List[Tensor]) -> List[Tensor]:
        if len(features) != 2:
            raise ValueError("FPN expects C4 and C5 features.")

        c4, c5 = features
        if c4.ndim != 4 or c5.ndim != 4 or c4.shape[1] != self.in_channels[0] or c5.shape[1] != self.in_channels[1] or c4.shape[0] != c5.shape[0]:
            raise ValueError("Expected C4/C5 `[N, C, H, W]` with the configured backbone channels.")
        if c5.shape[-2:] != tuple((size + 1) // 2 for size in c4.shape[-2:]):
            raise ValueError("C5 spatial dimensions must be half C4, rounded upward.")

        lateral5 = self.lateral5(c5)
        lateral4 = self.lateral4(c4) + F.interpolate(lateral5, size=c4.shape[-2:], mode='nearest')
        p4 = self.output4(lateral4)
        p5 = self.output5(lateral5)
        return [p4, p5, self.output6(p5)]
