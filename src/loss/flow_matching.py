import math
from typing import Tuple

import torch
from torch import Tensor


def _validate_pair(left: Tensor, right: Tensor) -> None:
    if left.ndim != 4 or left.shape[1] != 3 or min(left.shape) < 1 or left.shape != right.shape:
        raise ValueError("Flow tensors must share nonempty shape `[B, 3, H, W]`.")
    if left.device != right.device or left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError("Flow tensors must share a device and use FP32.")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Flow tensors must be finite.")


def gaussian_flow_path(
    clean: Tensor,
    time: Tensor,
    noise: Tensor,
    sigma_max: float = 0.3
) -> Tuple[Tensor, Tensor]:
    """
    Construct paired Gaussian-to-clean interpolation and its target velocity.

    Parameters
    ----------
    clean : Tensor
        FP32 clean RGB `[B, 3, H, W]` in `[0, 1]`, without artificial padding.
    time : Tensor
        FP32 per-image times `[B]`, sampled uniformly from `[0, 1]` by the caller.
    noise : Tensor
        Independent standard-normal draws matching `clean`; the caller owns RNG.
    sigma_max : float
        Fixed endpoint corruption standard deviation, default 0.3 in RGB units.

    Returns
    -------
    Tuple[Tensor, Tensor]
        Interpolated state and velocity, both matching `clean`. No noisy values
        are clamped. The target is `clean - noisy`, the derivative toward clean.

    Notes
    -----
    This is the paired zero-path-noise CFM objective used by upstream
    `trainer_flowpure.py --noise_type gauss`. Endpoint noise and path noise are
    distinct: no additional noise is applied to the interpolated state.

    .. References::
        Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le.
        [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
        *arXiv preprint arXiv:2210.02747*, 2022.

        Alexander Tong, Kilian Fatras, Nikolay Malkin, Guillaume Huguet, Yanlei Zhang, Jarrid Rector-
        Brooks, Guy Wolf, and Yoshua Bengio.
        [Improving and generalizing flow-based generative models with minibatch optimal transport](https://arxiv.org/abs/2302.00482).
        *arXiv preprint arXiv:2302.00482*, 2023.
    """
    _validate_pair(clean, noise)
    if (clean < 0).any() or (clean > 1).any():
        raise ValueError("Clean RGB must be in `[0, 1]`.")
    if time.shape != (clean.shape[0],) or time.device != clean.device or time.dtype != torch.float32:
        raise ValueError("Time must be FP32 `[B]` on the RGB device.")
    if not torch.isfinite(time).all() or (time < 0).any() or (time > 1).any():
        raise ValueError("Flow time must be finite and in `[0, 1]`.")
    if (
        isinstance(sigma_max, bool)
        or not isinstance(sigma_max, (int, float))
        or not math.isfinite(sigma_max)
        or sigma_max <= 0
    ):
        raise ValueError("Training noise standard deviation must be finite and positive.")

    with torch.autocast(device_type=clean.device.type, enabled=False):
        noisy = clean + sigma_max * noise
        weight = time[:, None, None, None]
        state = (1 - weight) * noisy + weight * clean
        velocity = clean - noisy

    if not torch.isfinite(state).all() or not torch.isfinite(velocity).all():
        raise ValueError("Gaussian path produced nonfinite values.")

    return state, velocity


def flow_matching_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """
    Compute FP32 mean squared velocity error on original, unpadded RGB pixels.

    Parameters
    ----------
    prediction : Tensor
        Predicted FP32 velocity `[B, 3, H, W]`; the U-Net already removes padding.
    target : Tensor
        Target FP32 velocity matching the prediction shape and device.

    Returns
    -------
    Tensor
        Differentiable scalar MSE, averaged over images, channels and pixels.
    """
    _validate_pair(prediction, target)
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        loss = (prediction - target).square().mean()

    if not torch.isfinite(loss):
        raise ValueError("Flow matching loss must be finite.")

    return loss
