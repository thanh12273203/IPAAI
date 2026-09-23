from pathlib import Path
from typing import Iterator

import pytest

import torch
from torchvision.models import resnet18

from src.configs import ModelConfig
from src.models import FPN, ImageEncoder, ResNet18


@pytest.fixture(autouse=True)
def limited_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_config_rejection() -> None:
    with pytest.raises(ValueError):
        ModelConfig(model_dim=0)

    with pytest.raises(ValueError):
        ModelConfig(fpn_variant='unknown')


def test_local_resnet_matches_independent_torchvision(tmp_path: Path) -> None:
    torch.manual_seed(3)
    oracle = resnet18(weights=None).eval()
    checkpoint = tmp_path / 'resnet18.pth'
    torch.save(oracle.state_dict(), checkpoint)
    local = ResNet18(str(checkpoint)).eval()
    images = torch.randn(2, 3, 65, 97)
    with torch.no_grad():
        features = oracle.maxpool(oracle.relu(oracle.bn1(oracle.conv1(images))))
        expected_c4 = oracle.layer3(oracle.layer2(oracle.layer1(features)))
        expected_c5 = oracle.layer4(expected_c4)
        actual = local(images)

    torch.testing.assert_close(actual[0], expected_c4)
    torch.testing.assert_close(actual[1], expected_c5)
    assert local.initialization['source'] == 'checkpoint'
    assert len(local.initialization['sha256']) == 64
    torch.save({'unexpected': torch.zeros(1)}, checkpoint)
    with pytest.raises(RuntimeError):
        ResNet18(str(checkpoint))


@pytest.mark.parametrize('model_dim', [128, 256])
def test_camera_order_and_odd_spatial_sizes(model_dim: int) -> None:
    model = ImageEncoder(ModelConfig(model_dim=model_dim)).eval()
    images = torch.randn(2, 6, 3, 65, 97)
    order = torch.tensor([4, 2, 5, 0, 1, 3])
    with torch.no_grad():
        features = model(images)
        permuted = model(images[:, order])
        separate = model(images[:1])

    for stride, level, reordered, first in zip((16, 32, 64), features, permuted, separate):
        assert level.shape == (2, 6, model_dim, (65 + stride - 1) // stride, (97 + stride - 1) // stride)
        torch.testing.assert_close(reordered, level[:, order])
        torch.testing.assert_close(first, level[:1])


def test_fpn_top_down_gradient_and_backbone_training() -> None:
    fpn = FPN(16)
    c4 = torch.randn(2, 256, 5, 7, requires_grad=True)
    c5 = torch.randn(2, 512, 3, 4, requires_grad=True)
    fpn([c4, c5])[0].square().mean().backward()
    assert c4.grad.abs().sum() > 0
    assert c5.grad.abs().sum() > 0
    model = ImageEncoder(ModelConfig(model_dim=16)).train()
    features = model(torch.randn(1, 6, 3, 64, 96))
    sum(level.square().mean() for level in features).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    assert model.backbone.conv1.weight.grad.abs().sum() > 0
    assert model.fpn.output6.weight.grad.abs().sum() > 0


def test_frozen_batch_norm_and_invalid_input() -> None:
    model = ImageEncoder(ModelConfig(model_dim=16, freeze_batch_norm=True)).train()
    before = model.backbone.bn1.running_mean.clone()
    model(torch.randn(1, 6, 3, 32, 32))
    torch.testing.assert_close(before, model.backbone.bn1.running_mean)
    assert model.backbone.bn1.weight.requires_grad
    with pytest.raises(ValueError, match='one temporal frame'):
        model(torch.zeros(1, 4, 6, 3, 32, 32))

    with pytest.raises(ValueError, match='Normalize'):
        model(torch.zeros(1, 6, 3, 32, 32, dtype=torch.uint8))

    with pytest.raises(ValueError, match='half C4'):
        model.fpn([torch.zeros(1, 256, 5, 7), torch.zeros(1, 512, 5, 7)])


def test_feature_preview_preserves_features() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from src.configs import DataConfig
    from src.utils.viz import plot_image_features

    model = ImageEncoder(ModelConfig(model_dim=16)).eval()
    images = torch.randn(1, 6, 3, 64, 96)
    with torch.no_grad():
        features = model(images)

    before = [level.clone() for level in features]
    figure = plot_image_features(images, features, DataConfig(image_size=(64, 96)), 'scratch')
    try:
        assert len(figure.axes) == 27
        assert 'scratch' in figure._suptitle.get_text()
        for actual, expected in zip(features, before):
            torch.testing.assert_close(actual, expected)

        figure.canvas.draw()
    finally:
        plt.close(figure)
