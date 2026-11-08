import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Generator, Tensor, nn


def _validate_images(images: Tensor, bounded: bool = False) -> None:
    if images.ndim != 4 or images.shape[1] != 3 or min(images.shape) < 1:
        raise ValueError("Images must have nonempty shape `[B, 3, H, W]`.")
    if images.dtype != torch.float32 or not torch.isfinite(images).all():
        raise ValueError("Images must contain finite FP32 values.")
    if bounded and ((images < 0).any() or (images > 1).any()):
        raise ValueError("Observation RGB must be in `[0, 1]`.")


def _time_batch(time: Union[float, Tensor], images: Tensor) -> Tensor:
    time = torch.as_tensor(time, dtype=torch.float32, device=images.device)
    if time.ndim == 0:
        time = time.expand(images.shape[0])
    if time.shape != (images.shape[0],) or not torch.isfinite(time).all():
        raise ValueError("Time must be a finite scalar or a tensor of shape `[B]`.")
    if (time < 0).any() or (time > 1).any():
        raise ValueError("Flow time must be in `[0, 1]`.")

    return time


def _normalization(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, channels // 4), channels)


class _FlowResidualBlock(nn.Module):
    def __init__(self, in_channels: int, channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = _normalization(in_channels)
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.time_projection = nn.Linear(time_dim, channels)
        self.norm2 = _normalization(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == channels else nn.Conv2d(in_channels, channels, 1)

    def forward(self, features: Tensor, time_embedding: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(features)))
        hidden = hidden + self.time_projection(F.silu(time_embedding))[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return (hidden + self.skip(features)) / math.sqrt(2)


class FlowVelocityUNet(nn.Module):
    """
    Predict RGB flow velocity with a compact time-conditioned residual U-Net.

    Parameters
    ----------
    width : int
        Base channel count, a positive multiple of eight.
    channel_multipliers : Tuple[int, ...]
        Channel multipliers from the finest to coarsest scale.
    blocks_per_scale : int
        Residual blocks in each encoder/decoder scale and the bottleneck.

    Notes
    -----
    This local architecture adapts Gaussian FlowPure's velocity objective; it is
    not checkpoint-compatible with the paper's DDPM++ implementation. There is
    no spatial attention, BatchNorm, dropout, or temporal/camera state. Each view
    is a separate batch item through the same weights. Sinusoidal embeddings use
    `1000 * t` with an MLP. Only the input size is padded, never resized.
    Defaults pad `450x800` to `456x800` on the right/bottom using edge values;
    output cropping excludes synthetic pixels from subsequent flow losses.
    Network execution stays FP32 even inside an outer autocast context.
    """

    def __init__(
        self,
        width: int = 64,
        channel_multipliers: Tuple[int, ...] = (1, 2, 2, 4),
        blocks_per_scale: int = 2
    ) -> None:
        super().__init__()
        if type(width) is not int or width < 8 or width % 8:
            raise ValueError("Width must be a positive multiple of eight.")
        if not channel_multipliers or any(type(value) is not int or value < 1 for value in channel_multipliers):
            raise ValueError("Channel multipliers must be positive integers.")
        if type(blocks_per_scale) is not int or blocks_per_scale < 1:
            raise ValueError("Blocks per scale must be a positive integer.")

        channels = [width * multiplier for multiplier in channel_multipliers]
        time_dim = width * 4
        self.padding_multiple = 2 ** (len(channels) - 1)
        self.register_buffer(
            'time_frequencies',
            torch.exp(-math.log(10000) * torch.arange(width // 2, dtype=torch.float32) / (width // 2 - 1))
        )
        self.time_mlp = nn.Sequential(nn.Linear(width, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.input_projection = nn.Conv2d(3, channels[0], 3, padding=1)
        self.encoder = nn.ModuleList([
            nn.ModuleList([_FlowResidualBlock(channel, channel, time_dim) for _ in range(blocks_per_scale)])
            for channel in channels
        ])
        self.downsample = nn.ModuleList([
            nn.Conv2d(left, right, 3, stride=2, padding=1) for left, right in zip(channels[:-1], channels[1:])
        ])
        self.bottleneck = nn.ModuleList([
            _FlowResidualBlock(channels[-1], channels[-1], time_dim) for _ in range(blocks_per_scale)
        ])
        self.upsample = nn.ModuleList([
            nn.Conv2d(channels[index + 1], channels[index], 3, padding=1)
            for index in reversed(range(len(channels) - 1))
        ])
        self.decoder = nn.ModuleList([
            nn.ModuleList([
                _FlowResidualBlock(channel * 2 if block == 0 else channel, channel, time_dim)
                for block in range(blocks_per_scale)
            ])
            for channel in reversed(channels[:-1])
        ])
        self.output_norm = _normalization(channels[0])
        self.output_projection = nn.Conv2d(channels[0], 3, 3, padding=1)

    def forward(self, time: Union[float, Tensor], images: Tensor) -> Tensor:
        """
        Predict unbounded velocity at time `t` without detaching input gradients.

        Parameters
        ----------
        time : float or Tensor
            Scalar time or per-image times `[B]`, in `[0, 1]`.
        images : Tensor
            Finite FP32 states `[B, 3, H, W]`; noisy states may exceed RGB bounds.

        Returns
        -------
        Tensor
            FP32 velocity matching the original unpadded input shape.
        """
        _validate_images(images)
        if self.input_projection.weight.dtype != torch.float32:
            raise ValueError("The velocity network must retain FP32 weights.")

        time = _time_batch(time, images)
        height, width = images.shape[-2:]
        with torch.autocast(device_type=images.device.type, enabled=False):
            angles = 1000 * time[:, None] * self.time_frequencies[None]
            embedding = self.time_mlp(torch.cat((angles.sin(), angles.cos()), dim=1))
            padded = F.pad(
                images,
                (0, -width % self.padding_multiple, 0, -height % self.padding_multiple),
                mode='replicate'
            )
            features = self.input_projection(padded)
            skips = []
            for index, blocks in enumerate(self.encoder):
                for block in blocks:
                    features = block(features, embedding)

                if index < len(self.downsample):
                    skips.append(features)
                    features = self.downsample[index](features)

            for block in self.bottleneck:
                features = block(features, embedding)

            for projection, blocks, skip in zip(self.upsample, self.decoder, reversed(skips)):
                features = projection(F.interpolate(features, size=skip.shape[-2:], mode='nearest'))
                features = torch.cat((features, skip), dim=1)
                for block in blocks:
                    features = block(features, embedding)

            velocity = self.output_projection(F.silu(self.output_norm(features)))

        return velocity[:, :, :height, :width]


@dataclass(frozen=True)
class FlowPureOutput:
    """
    Purified RGB and the fraction of output values clipped for each image.

    Parameters
    ----------
    images : Tensor
        Differentiable FP32 RGB `[B, 3, H, W]`, bounded by `[0, 1]`.
    clipped_fraction : Tensor
        FP32 diagnostics `[B]`, measured before final clamping.
    """

    images: Tensor
    clipped_fraction: Tensor


class GaussianFlowPure(nn.Module):
    """
    Purify RGB using additive Gaussian noise followed by forward Euler flow.

    Parameters
    ----------
    velocity_model : nn.Module
        Velocity function called as `velocity_model(time, images)`.
        Weights must be trained separately; construction does not imply efficacy.
    sigma_max : float
        Training corruption standard deviation in RGB `[0,1]` units, not variance.
    sigma : float
        Inference noise standard deviation, between zero and `sigma_max`.
    steps : int
        Number of Euler intervals from `1 - sigma / sigma_max` to one.

    Notes
    -----
    Uses the Gaussian-trained variant in FlowPure Appendix A.3, not upstream
    `flowpure_stoch.py`. See https://arxiv.org/pdf/2505.13280v1. Ten intervals
    have ten increments whose sum is `1 - t_start`; the upstream Gaussian
    sampler's `N-1` denominator is intentionally not reproduced. Only final
    RGB is clipped. All steps remain differentiable for adaptive evaluation;
    callers freeze model parameters and choose `no_grad` only for ordinary replay.
    """

    def __init__(
        self,
        velocity_model: nn.Module,
        sigma_max: float = 0.3,
        sigma: float = 0.15,
        steps: int = 10
    ) -> None:
        super().__init__()
        for name, value in (('sigma_max', sigma_max), ('sigma', sigma)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"`{name}` must be a finite number.")

        if sigma_max <= 0 or not 0 <= sigma <= sigma_max:
            raise ValueError("Require `sigma_max > 0` and `0 <= sigma <= sigma_max`.")
        if type(steps) is not int or steps < 1:
            raise ValueError("Euler steps must be a positive integer.")

        self.velocity_model = velocity_model
        self.sigma_max = float(sigma_max)
        self.sigma = float(sigma)
        self.steps = steps

    def forward(
        self,
        images: Tensor,
        noise: Optional[Tensor] = None,
        generator: Optional[Generator] = None
    ) -> FlowPureOutput:
        """
        Run purification with explicit noise or a caller-owned random generator.

        Parameters
        ----------
        images : Tensor
            Finite FP32 RGB `[B, 3, H, W]` in `[0, 1]`.
        noise : Tensor, optional
            Standard-normal draws with the same shape/device/dtype as `images`.
            Explicit draws allow paired comparisons and camera-batch independence.
        generator : Generator, optional
            Device-compatible local generator, required when noise is omitted.
            Mutually exclusive with `noise`; global RNG state is never reset/used.

        Returns
        -------
        FlowPureOutput
            Purified pixels and per-image clipping diagnostics. At `sigma=0`,
            return exact identity without sampling noise or invoking the network.
        """
        _validate_images(images, bounded=True)
        if noise is not None and generator is not None:
            raise ValueError("Provide explicit noise or a generator, not both.")
        if self.sigma == 0:
            return FlowPureOutput(images, images.new_zeros(images.shape[0]))

        if noise is None:
            if generator is None:
                raise ValueError("Purification requires explicit noise or a local generator.")

            noise = torch.randn(images.shape, generator=generator, device=images.device, dtype=torch.float32)

        if noise.shape != images.shape or noise.device != images.device or noise.dtype != torch.float32:
            raise ValueError("Noise must match the RGB shape/device and use FP32.")
        if not torch.isfinite(noise).all():
            raise ValueError("Noise must be finite.")

        with torch.autocast(device_type=images.device.type, enabled=False):
            state = images + self.sigma * noise
            times = torch.linspace(
                1 - self.sigma / self.sigma_max,
                1,
                self.steps + 1,
                device=images.device,
                dtype=torch.float32
            )
            for start, end in zip(times[:-1], times[1:]):
                velocity = self.velocity_model(start.expand(images.shape[0]), state)
                if velocity.shape != images.shape or velocity.dtype != torch.float32 or velocity.device != images.device:
                    raise ValueError("Velocity must match the RGB shape/device and use FP32.")
                if not torch.isfinite(velocity).all():
                    raise ValueError("Flow velocity must be finite.")

                state = state + (end - start) * velocity
                if not torch.isfinite(state).all():
                    raise ValueError("Flow integration produced a nonfinite state.")

            clipped = ((state < 0) | (state > 1)).float().mean(dim=(1, 2, 3))
            return FlowPureOutput(state.clamp(0, 1), clipped)
