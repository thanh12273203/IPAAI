from dataclasses import dataclass
from typing import Callable, List, Optional

import torch
from torch import Tensor

from ..configs import PGDConfig
from ..utils.data import CAMERA_CHANNELS
from ..contracts import AttackTraceEntry


def _camera_mask(rgb: Tensor, config: PGDConfig) -> Tensor:
    if rgb.ndim != 5 or rgb.shape[:3] != (1, 6, 3) or rgb.numel() == 0 or rgb.dtype != torch.float32:
        raise ValueError("PGD requires nonempty FP32 RGB shaped `[1, 6, 3, H, W]`.")
    if not torch.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 1).any():
        raise ValueError("Clean RGB must be finite and within [0, 1].")
    if any(camera not in CAMERA_CHANNELS for camera in config.cameras):
        raise ValueError("Attack camera names must belong to the nuScenes camera channels.")

    return torch.tensor([camera in config.cameras for camera in CAMERA_CHANNELS], device=rgb.device).view(1, 6, 1, 1, 1)


def bounded_random_noise(rgb: Tensor, config: PGDConfig) -> Tensor:
    """
    Produce the bounded uniform-noise control on exactly the selected cameras.

    Parameters
    ----------
    rgb : Tensor
        Resized clean FP32 RGB `[1, 6, 3, H, W]` in `[0, 1]`.
    config : PGDConfig
        Camera support, seed, and per-pixel budget.

    Returns
    -------
    Tensor
        Detached perturbed RGB with unchanged unselected cameras.
    """
    mask = _camera_mask(rgb, config)
    generator = torch.Generator(device=rgb.device).manual_seed(config.seed)
    noise = torch.empty_like(rgb).uniform_(-config.epsilon, config.epsilon, generator=generator)
    return torch.where(mask, (rgb.detach() + noise).clamp(0, 1), rgb.detach())


@dataclass(frozen=True)
class PGDResult:
    """
    Best evaluated RGB candidate and optimization diagnostics.

    Notes
    -----
    `restart=-1` and `iteration=-1` identify selection of the clean input.
    `empty_targets` is recorded independently from attack effectiveness.
    An increased surrogate objective does not guarantee lower detection metrics.
    """

    rgb: Tensor
    clean_objective: float
    best_objective: float
    restart: int
    iteration: int
    status: str
    empty_targets: bool
    linf: float
    trace: List[AttackTraceEntry]


def projected_gradient_ascent(
    rgb: Tensor,
    objective: Callable[[Tensor], Tensor],
    config: PGDConfig,
    *,
    empty_targets: bool = False,
    spatial_mask: Optional[Tensor] = None
) -> PGDResult:
    """
    Maximize a scalar objective with camera-masked Linf PGD in RGB space.

    Parameters
    ----------
    rgb : Tensor
        One synchronized six-camera observation `[1, 6, 3, H, W]`, FP32 `[0, 1]`.
    objective : Callable[[Tensor], Tensor]
        Differentiable scalar callback using a frozen evaluation-mode detector
        and fixed preceding state. It must never commit trial temporal states.
    config : PGDConfig
        Budget, step size, iterations, restarts, camera names, and seed.
    empty_targets : bool
        Whether this observation has no prepared targets; recorded explicitly.
    spatial_mask : Tensor, optional
        Fixed Boolean support `[1, 6, 1, H, W]` intersected with camera support.
        Masked random starts sample uniformly between the RGB budget bounds.

    Returns
    -------
    PGDResult
        Highest-objective evaluated candidate including clean RGB, random starts,
        and the final update. Pixels outside camera/spatial support remain
        bitwise unchanged. Empty spatial support returns `empty_mask` status.

    Notes
    -----
    Uses image-only `autograd.grad`, not an optimizer or parameter backward.
    Nonfinite objectives/gradients raise rather than emitting a misleading attack.
    The caller owns parameter freezing, state commitment, and artifact persistence.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("PGD cannot run inside inference mode; input gradients are required.")

    mask = _camera_mask(rgb, config)
    if spatial_mask is not None:
        if spatial_mask.dtype != torch.bool or spatial_mask.shape != (1, 6, 1, *rgb.shape[-2:]) or spatial_mask.device != rgb.device:
            raise ValueError("Spatial mask must be Boolean `[1, 6, 1, H, W]` on the RGB device.")

        mask = mask & spatial_mask.detach().clone()

    clean = rgb.detach().clone()
    lower, upper = (clean - config.epsilon).clamp(0, 1), (clean + config.epsilon).clamp(0, 1)
    generator = torch.Generator(device=rgb.device).manual_seed(config.seed)
    trace = []
    best = clean.clone()
    best_restart = best_iteration = -1
    disconnected = False

    def evaluate(value: Tensor, restart: int, iteration: int) -> Tensor:
        score = objective(value)
        if score.ndim != 0 or not torch.isfinite(score):
            raise ValueError("Attack objective must be a finite scalar.")

        trace.append({'restart': restart, 'iteration': iteration, 'objective': float(score.detach())})
        return score

    with torch.enable_grad(), torch.autocast(device_type=rgb.device.type, enabled=False):
        # Evaluate clean with the same gradient-enabled forward path as trials.
        value = clean.clone().requires_grad_()
        score = evaluate(value, -1, -1)
        clean_score = best_score = float(score.detach())
        del score, value
        if config.epsilon > 0 and mask.any():
            for restart in range(config.restarts):
                if spatial_mask is not None and config.random_start:
                    initial = lower + torch.rand(clean.shape, device=clean.device, generator=generator) * (upper - lower)
                else:
                    noise = torch.empty_like(clean).uniform_(
                        -config.epsilon,
                        config.epsilon,
                        generator=generator
                    ) if config.random_start else torch.zeros_like(clean)
                    initial = (clean + noise).clamp(0, 1)

                value = torch.where(mask, initial, clean)
                for iteration in range(config.iterations + 1):
                    value = value.detach().requires_grad_()
                    score = evaluate(value, restart, iteration)
                    scalar = float(score.detach())
                    if scalar > best_score:
                        best, best_score = value.detach().clone(), scalar
                        best_restart, best_iteration = restart, iteration

                    if iteration == config.iterations:
                        del score
                        break

                    gradient = torch.autograd.grad(score, value, allow_unused=True)[0] if score.requires_grad else None
                    if gradient is None:
                        disconnected = True
                        del score
                        break
                    if not torch.isfinite(gradient).all():
                        raise ValueError("Attack input gradients must be finite.")

                    with torch.no_grad():
                        proposal = value + config.step_size * gradient.sign()
                        value = torch.where(mask, torch.minimum(torch.maximum(proposal, lower), upper), clean)

                    del score, gradient

    status = 'improved' if best_score > clean_score else ('no_input_gradient' if disconnected else 'ineffective')
    if not mask.any():
        status = 'empty_mask'

    return PGDResult(
        best,
        clean_score,
        best_score,
        best_restart,
        best_iteration,
        status,
        empty_targets,
        float((best - clean).abs().max()),
        trace
    )
