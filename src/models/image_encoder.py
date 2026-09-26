from typing import List, Optional

from torch import Tensor, nn

from .fpn import FPN
from .resnet import ResNet18, ResNet50
from ..configs import ModelConfig


class ImageEncoder(nn.Module):
    """
    Share one ResNet/FPN across all six cameras of one temporal frame.

    Parameters
    ----------
    config : ModelConfig, optional
        Backbone initialization, BatchNorm policy, and FPN width.
    initialize_backbone : bool
        False skips external weights when a complete model checkpoint will
        immediately be loaded. The recorded model configuration is preserved.

    Notes
    -----
    Inputs are normalized images `[B, 6, 3, H, W]`; outputs are a `List[Tensor]`
    with shapes `[B, 6, C, H16, W16]`, `[B, 6, C, H32, W32]`, and
    `[B, 6, C, H64, W64]`. Camera order is preserved. Time is deliberately
    external: historical frames will run under `no_grad`, current frames with
    gradients, when the temporal encoder is implemented.
    """

    def __init__(self, config: Optional[ModelConfig] = None, initialize_backbone: bool = True) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        backbone = ResNet18 if self.config.backbone == 'resnet18' else ResNet50
        self.backbone = backbone(
            checkpoint=self.config.backbone_checkpoint if initialize_backbone else None,
            freeze_batch_norm=self.config.freeze_batch_norm,
            weights=self.config.backbone_weights if initialize_backbone else None
        )
        self.fpn = FPN(self.config.model_dim, self.backbone.output_channels)

    def forward(self, images: Tensor) -> List[Tensor]:
        if images.ndim != 5 or images.shape[1:3] != (6, 3) or images.shape[0] < 1:
            raise ValueError("Expected one temporal frame with images `[B, 6, 3, H, W]`.")

        batch, cameras = images.shape[:2]
        features = self.fpn(self.backbone(images.reshape(batch * cameras, *images.shape[2:])))
        return [level.reshape(batch, cameras, *level.shape[1:]) for level in features]
