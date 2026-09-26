import hashlib
from pathlib import Path
from typing import List, Optional

import torch
from torch import Tensor, nn


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels)
            )

    def forward(self, images: Tensor) -> Tensor:
        residual = images if self.downsample is None else self.downsample(images)

        # Apply the first convolutional layer, batch normalization, and ReLU activation.
        features = self.conv1(images)
        features = self.bn1(features)
        features = self.relu(features)

        # Apply the second convolutional layer and batch normalization.
        features = self.conv2(features)
        features = self.bn2(features)

        # Add the residual connection and apply ReLU activation.
        features = self.relu(features + residual)
        return features


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, channels * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != channels * 4:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels * 4, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels * 4)
            )

    def forward(self, images: Tensor) -> Tensor:
        residual = images if self.downsample is None else self.downsample(images)
        features = self.relu(self.bn1(self.conv1(images)))
        features = self.relu(self.bn2(self.conv2(features)))
        return self.relu(self.bn3(self.conv3(features)) + residual)


class ResNet18(nn.Module):
    """
    Locally implemented ResNet18 exposing C4 and C5 image features.

    Parameters
    ----------
    checkpoint : str, optional
        Local plain state dictionary or dictionary under `state_dict`. Standard
        torchvision ResNet18 weights are compatible; only `fc.weight` and
        `fc.bias` are discarded. Other key/shape mismatches fail strictly.
    freeze_batch_norm : bool
        Freeze running statistics while retaining trainable affine parameters.

    weights : str, optional
        Explicit `IMAGENET1K_V1` selection downloads official PyTorch weights
        into `logs/pretrained`. Mutually exclusive with a local checkpoint.

    Notes
    -----
    Inputs are normalized RGB `[N, 3, H, W]`. Outputs are C4 `[N, 256, H16, W16]`
    and C5 `[N, 512, H32, W32]`, with spatial sizes rounded upward. All cameras
    use the same instance. Initialization provenance includes checkpoint SHA256.

    .. References::
    Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
    [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
    In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 770-778, 2016.
    """

    architecture = 'resnet18'
    block = _BasicBlock
    stage_counts = (2, 2, 2, 2)
    output_channels = (256, 512)
    weight_files = {'IMAGENET1K_V1': 'resnet18-f37072fd.pth'}

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        freeze_batch_norm: bool = False,
        weights: Optional[str] = None
    ) -> None:
        super().__init__()
        self.freeze_batch_norm = freeze_batch_norm
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        expansion = self.block.expansion
        self.layer1 = self._stage(64, 64, 1, self.stage_counts[0])
        self.layer2 = self._stage(64 * expansion, 128, 2, self.stage_counts[1])
        self.layer3 = self._stage(128 * expansion, 256, 2, self.stage_counts[2])
        self.layer4 = self._stage(256 * expansion, 512, 2, self.stage_counts[3])
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        if weights is not None:
            if checkpoint is not None or weights not in self.weight_files:
                raise ValueError("Choose supported ImageNet weights or a local checkpoint, not both.")

            filename = self.weight_files[weights]
            cache = Path('logs/pretrained')
            torch.hub.load_state_dict_from_url(
                f'https://download.pytorch.org/models/{filename}',
                model_dir=str(cache),
                map_location='cpu',
                check_hash=True,
                weights_only=True
            )
            checkpoint = str(cache / filename)

        self.initialization = {'source': 'scratch', 'checkpoint': None, 'sha256': None}
        if checkpoint is not None:
            path = Path(checkpoint).expanduser().resolve()
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                stream.seek(0)
                state = torch.load(stream, map_location='cpu', weights_only=True)

            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            if not isinstance(state, dict):
                raise ValueError("Expected a ResNet state dictionary.")

            state = {key: value for key, value in state.items() if key not in ('fc.weight', 'fc.bias')}
            self.load_state_dict(state, strict=True)
            self.initialization = {'source': 'checkpoint', 'checkpoint': str(path), 'sha256': digest}
            if weights is not None:
                self.initialization.update({'source': 'imagenet', 'weights': weights, 'architecture': self.architecture})

        self.train(self.training)

    @classmethod
    def _stage(cls, in_channels: int, channels: int, stride: int, count: int) -> nn.Sequential:
        return nn.Sequential(
            cls.block(in_channels, channels, stride),
            *[cls.block(channels * cls.block.expansion, channels) for _ in range(count - 1)]
        )

    def train(self, mode: bool = True) -> 'ResNet18':
        super().train(mode)
        if self.freeze_batch_norm:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

        return self

    def forward(self, images: Tensor) -> List[Tensor]:
        if images.ndim != 4 or images.shape[1] != 3 or min(images.shape[0], *images.shape[-2:]) < 1:
            raise ValueError("Expected RGB images `[N, 3, H, W]` with positive dimensions.")
        if not images.is_floating_point():
            raise ValueError("Normalize RGB images before the backbone.")

        # Apply the first convolutional layer, batch normalization, ReLU, and max pooling.
        features = self.conv1(images)
        features = self.bn1(features)
        features = self.relu(features)
        features = self.maxpool(features)

        # Apply the ResNet layers to extract C4 and C5 features.
        features = self.layer1(features)
        features = self.layer2(features)
        c4 = self.layer3(features)
        c5 = self.layer4(c4)
        return [c4, c5]


class ResNet50(ResNet18):
    """
    Local torchvision-compatible ResNet50 with C4/C5 outputs.

    Parameters
    ----------
    checkpoint : str, optional
        Local ResNet50 state dictionary; the classification layer is discarded.
    freeze_batch_norm : bool
        Freeze running statistics while retaining trainable affine parameters.
    weights : str, optional
        `IMAGENET1K_V1` or `IMAGENET1K_V2`, explicitly downloaded from PyTorch
        into `logs/pretrained`. None initializes from scratch.

    Notes
    -----
    Bottleneck strides are in the 3x3 convolution (ResNet v1.5). Outputs have
    1024 and 2048 channels at strides 16 and 32. Checkpoint keys and shapes
    are checked strictly, and the loaded file's SHA256 is recorded.

    .. References::
    Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
    [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
    In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 770-778, 2016.
    """

    architecture = 'resnet50'
    block = _Bottleneck
    stage_counts = (3, 4, 6, 3)
    output_channels = (1024, 2048)
    weight_files = {
        'IMAGENET1K_V1': 'resnet50-0676ba61.pth',
        'IMAGENET1K_V2': 'resnet50-11ad3fa6.pth'
    }
