from typing import Tuple

import pytest

import torch

from src.utils.data.transforms import ImagePreprocessor, resize_intrinsics


def test_resize_normalizes_rgb_and_preserves_leading_axes() -> None:
    rgb = torch.tensor([0, 128, 255], dtype=torch.uint8).view(1, 1, 3, 1, 1)
    images = rgb.expand(2, 6, 3, 6, 8).clone()
    intrinsics = torch.tensor([[10.0, 2.0, 4.0], [0.0, 12.0, 3.0], [0.0, 0.0, 1.0]])
    intrinsics = intrinsics.expand(2, 6, 3, 3).clone()
    original_images, original_intrinsics = images.clone(), intrinsics.clone()
    transform = ImagePreprocessor(
        (3, 4),
        mean=(0.1, 0.2, 0.3),
        std=(0.5, 1.0, 2.0)
    )
    output, scaled = transform(images, intrinsics)

    assert output.shape == (2, 6, 3, 3, 4)
    expected = rgb.float() / 255 - torch.tensor([0.1, 0.2, 0.3]).view(1, 1, 3, 1, 1)
    expected = expected / torch.tensor([0.5, 1.0, 2.0]).view(1, 1, 3, 1, 1)
    torch.testing.assert_close(output, expected.expand_as(output))
    torch.testing.assert_close(
        scaled[0, 0],
        torch.tensor([[5.0, 1.0, 2.0], [0.0, 6.0, 1.5], [0.0, 0.0, 1.0]])
    )
    assert output.dtype == scaled.dtype == torch.float32
    assert torch.equal(images, original_images)
    assert torch.equal(intrinsics, original_intrinsics)
    assert torch.equal(transform(images, intrinsics)[0], output)


def test_intrinsic_scaling_uses_independent_height_width_ratios() -> None:
    intrinsics = torch.tensor([[20.0, 2.0, 10.0], [0.0, 30.0, 5.0], [0.0, 0.0, 1.0]])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        scaled = resize_intrinsics(intrinsics, (10, 20), (3, 8))

    torch.testing.assert_close(
        scaled,
        torch.tensor([[8.0, 0.8, 4.0], [0.0, 9.0, 1.5], [0.0, 0.0, 1.0]])
    )
    assert scaled.dtype == torch.float32


@pytest.mark.parametrize('size', [(0, 8), (4, -1), (2.5, 8), (True, 4)])
def test_invalid_output_size_fails(size: Tuple) -> None:
    with pytest.raises(ValueError, match='positive integer'):
        ImagePreprocessor(size)


@pytest.mark.parametrize('std', [(1, 0, 1), (1, -1, 1), (1, float('nan'), 1), (1, 2)])
def test_invalid_normalization_fails(std: Tuple) -> None:
    with pytest.raises(ValueError, match='std'):
        ImagePreprocessor(std=std)


def test_rejects_float_images_and_mismatched_intrinsics() -> None:
    transform = ImagePreprocessor()
    with pytest.raises(ValueError, match='uint8'):
        transform(torch.zeros(6, 3, 4, 8), torch.eye(3).expand(6, 3, 3))

    with pytest.raises(ValueError, match='leading dimensions'):
        transform(torch.zeros(6, 3, 4, 8, dtype=torch.uint8), torch.eye(3))
