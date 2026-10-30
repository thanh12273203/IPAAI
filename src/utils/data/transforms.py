from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def resize_intrinsics(
    intrinsics: Tensor,
    original_size: Tuple[int, int],
    output_size: Tuple[int, int]
) -> Tensor:
    """
    Scale camera intrinsics into resized-image pixel coordinates in FP32.

    Parameters
    ----------
    intrinsics : Tensor
        Original pixel intrinsics with shape `[..., 3, 3]`.
    original_size : Tuple[int, int]
        Original image height and width.
    output_size : Tuple[int, int]
        Resized image height and width.

    Returns
    -------
    Tensor
        New FP32 intrinsics. The input is not modified. Entire first/second
        rows are scaled, including skew, using exact width/height ratios.
    """
    for size in (original_size, output_size):
        if len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
            raise ValueError("Image sizes must contain positive integer height and width.")

    if intrinsics.shape[-2:] != (3, 3) or not torch.isfinite(intrinsics).all():
        raise ValueError("Intrinsics must be finite matrices with shape `[..., 3, 3]`.")

    with torch.autocast(device_type=intrinsics.device.type, enabled=False):
        scaled = intrinsics.float().clone()
        scaled[..., 0, :] *= output_size[1] / original_size[1]
        scaled[..., 1, :] *= output_size[0] / original_size[0]

    return scaled


class ImagePreprocessor:
    """
    Resize uint8 RGB images and normalize using explicit RGB statistics.

    Parameters
    ----------
    output_size : Tuple[int, int]
        Height and width, defaulting to 450 x 800. No crop or padding is used;
        choose the source aspect ratio to avoid stretching.
    mean : Sequence[float]
        RGB means on the `[0, 1]` scale. Defaults are ImageNet statistics; this
        normalization does not imply pretrained backbone initialization.
    std : Sequence[float]
        Positive RGB standard deviations on the `[0, 1]` scale.

    Notes
    -----
    Uses antialiased bilinear interpolation with `align_corners`=False. The
    calibration contract scales intrinsic rows by sx/sy without a half-pixel
    principal-point shift. Save `output_size`, mean, std and interpolation policy
    in future run configurations. Training and validation use the same
    deterministic transform; no augmentation is applied.
    """

    def __init__(
        self,
        output_size: Tuple[int, int] = (450, 800),
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225)
    ) -> None:
        resize_intrinsics(torch.eye(3), (1, 1), output_size)
        mean_tensor = torch.as_tensor(mean, dtype=torch.float32)
        std_tensor = torch.as_tensor(std, dtype=torch.float32)
        if mean_tensor.shape != (3,) or not torch.isfinite(mean_tensor).all():
            raise ValueError("mean must contain three finite RGB values.")

        if (
            std_tensor.shape != (3,)
            or not torch.isfinite(std_tensor).all()
            or (std_tensor <= 0).any()
        ):
            raise ValueError("std must contain three finite, positive RGB values.")

        self.output_size = tuple(output_size)
        self.mean = tuple(float(value) for value in mean)
        self.std = tuple(float(value) for value in std)

    def __call__(self, images: Tensor, intrinsics: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Preprocess images and their paired intrinsics without mutating inputs.

        Parameters
        ----------
        images : Tensor
            Native uint8 RGB tensor `[..., 3, H, W]`.
        intrinsics : Tensor
            Matching `[..., 3, 3]` pixel intrinsics on the same device.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Normalized FP32 images and resized FP32 intrinsics, preserving all
            leading dimensions and camera ordering.
        """
        rgb, scaled_intrinsics = self.resize_rgb(images, intrinsics)
        return self.normalize(rgb), scaled_intrinsics

    def resize_rgb(self, images: Tensor, intrinsics: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Resize native images and calibration before attack or normalization.

        Parameters
        ----------
        images : Tensor
            Native uint8 RGB tensor `[..., 3, H, W]`.
        intrinsics : Tensor
            Matching `[..., 3, 3]` pixel intrinsics on the same device.

        Returns
        -------
        Tuple[Tensor, Tensor]
            Resized FP32 RGB in `[0, 1]` and resized FP32 intrinsics. Leading
            dimensions and camera order are preserved; inputs are not modified.
            Bilinear roundoff outside the uint8 source range is clamped here.
            Apply perturbations afterward, then call `normalize`, which still
            rejects out-of-range observations without clamping them.
        """
        if images.ndim < 3 or images.shape[-3] != 3 or images.dtype != torch.uint8:
            raise ValueError("Images must be uint8 RGB tensors shaped `[..., 3, H, W]`.")
        if images.numel() == 0:
            raise ValueError("Images must not be empty.")
        if intrinsics.shape != images.shape[:-3] + (3, 3):
            raise ValueError("Image and intrinsic leading dimensions must match.")
        if images.device != intrinsics.device:
            raise ValueError("Images and intrinsics must be on the same device.")

        scaled_intrinsics = resize_intrinsics(
            intrinsics,
            tuple(images.shape[-2:]),
            self.output_size
        )
        with torch.autocast(device_type=images.device.type, enabled=False):
            rgb = images.reshape(-1, 3, *images.shape[-2:]).float() / 255.0
            rgb = F.interpolate(
                input=rgb,
                size=self.output_size,
                mode='bilinear',
                align_corners=False,
                antialias=True
            )
            # Positive bilinear weights preserve the source range in exact arithmetic.
            rgb = rgb.clamp(0, 1)
            rgb = rgb.reshape(*images.shape[:-3], 3, *self.output_size)

        return rgb, scaled_intrinsics

    def normalize(self, rgb: Tensor) -> Tensor:
        """
        Normalize resized RGB while preserving gradients to the input.

        Parameters
        ----------
        rgb : Tensor
            Finite floating-point RGB in `[0, 1]`, shaped `[..., 3, H, W]`
            with spatial dimensions matching `output_size`. Attack budgets
            apply to this input, before normalization.

        Returns
        -------
        Tensor
            Normalized FP32 images with unchanged shape and device. The input
            is neither modified nor detached. Invalid values are rejected,
            not clamped; attack code must enforce its own RGB constraints.
        """
        if rgb.ndim < 3 or rgb.shape[-3] != 3 or not rgb.is_floating_point():
            raise ValueError("RGB must be floating-point tensors shaped `[..., 3, H, W]`.")
        if rgb.numel() == 0 or tuple(rgb.shape[-2:]) != self.output_size:
            raise ValueError("RGB must be nonempty with spatial dimensions matching `output_size`.")
        if not torch.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 1).any():
            raise ValueError("RGB values must be finite and within `[0, 1]` before normalization.")

        with torch.autocast(device_type=rgb.device.type, enabled=False):
            values = rgb.float()
            mean = values.new_tensor(self.mean).view(3, 1, 1)
            std = values.new_tensor(self.std).view(3, 1, 1)
            normalized = (values - mean) / std

        return normalized
