from typing import Callable, Dict, Tuple

import torch
from torch import Tensor, nn

from .localization import FixedLocalizationObjective
from .objectives import FinalClassificationObjective
from .pgd import PGDResult, projected_gradient_ascent
from ..configs import LossConfig, PatchPlacementConfig, PGDConfig
from ..utils.data import CAMERA_CHANNELS
from ..contracts import DetectionData, PatchPlacement


def build_patch_controls(
    rgb: Tensor,
    mask: Tensor,
    seed: int = 42,
    constant_color: Tuple[float, float, float] = (0.5, 0.5, 0.5)
) -> Dict[str, Tensor]:
    """
    Composite random-texture and constant-color controls on fixed patch support.

    Parameters
    ----------
    rgb : Tensor
        Clean FP32 `[1, 6, 3, H, W]` observation in `[0, 1]`.
    mask : Tensor
        Boolean `[1, 6, 1, H, W]` mask on the same device as `rgb`.
    seed : int
        Local seed for one uniform `[0, 1]` texture, without objective selection.
    constant_color : Tuple[float, float, float]
        Constant RGB values before normalization, defaulting to mid-gray.

    Returns
    -------
    Dict[str, Tensor]
        Detached `random_texture` and `constant_color` observations. Pixels
        outside the mask are bitwise identical to clean RGB. Matching seeds and
        image dimensions give identical random pixels on overlapping supports,
        independent of mask size. Global RNG state and inputs remain unchanged.
    """
    if rgb.ndim != 5 or rgb.shape[:3] != (1, 6, 3) or rgb.numel() == 0 or rgb.dtype != torch.float32:
        raise ValueError("Patch controls require FP32 RGB `[1, 6, 3, H, W]`.")
    if not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Patch control RGB must be finite and within `[0, 1]`.")
    if mask.shape != (1, 6, 1, *rgb.shape[-2:]) or mask.dtype != torch.bool or mask.device != rgb.device:
        raise ValueError("Patch control mask must be Boolean `[1, 6, 1, H, W]` on the RGB device.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Patch control seed must be an integer in `[0, 2**63)`.")

    color = rgb.new_tensor(constant_color)
    if color.shape != (3,) or not torch.isfinite(color).all() or color.min() < 0 or color.max() > 1:
        raise ValueError("Constant patch color must contain three finite RGB values in `[0, 1]`.")

    generator = torch.Generator(device=rgb.device).manual_seed(seed)
    texture = torch.rand(rgb.shape, dtype=rgb.dtype, device=rgb.device, generator=generator)
    clean = rgb.detach()
    return {
        'random_texture': torch.where(mask, texture, clean),
        'constant_color': torch.where(mask, color.view(1, 1, 3, 1, 1), clean)
    }


def build_patch_objective(
    config: PatchPlacementConfig,
    placement: PatchPlacement,
    clean_decoded: Dict[str, Tensor],
    targets: DetectionData,
    loss_config: LossConfig,
    center_range: Tuple[float, ...]
) -> nn.Module:
    """
    Bind the shared attack objective to a fixed object-centered placement.

    Parameters
    ----------
    config : PatchPlacementConfig
        Objective and clean association distance used for placement.
    placement : Dict
        Successful result from `build_patch_masks` for this clean observation.
    clean_decoded : Dict[str, Tensor]
        The same clean decoded detections used to select the patch target.
    targets : Dict[str, Tensor]
        Full prepared current-frame targets in their original order.
    loss_config : LossConfig
        Frozen detector classification loss configuration.
    center_range : Tuple[float, ...]
        Frozen box normalization bounds.

    Returns
    -------
    nn.Module
        Shared final classification loss over all targets, or localization error
        for only the selected clean-associated object. Call with raw predictions
        and the full target list. The patch mask controls image support, while
        classification remains the existing untargeted detector objective.
    """
    if placement['status'] != 'placed' or placement['target'] is None or not placement['mask'].any():
        raise ValueError("Patch objective requires an eligible placed target.")
    if config.objective == 'classification':
        return FinalClassificationObjective(loss_config, center_range)

    selected = placement['target']
    objective = FixedLocalizationObjective(
        clean_decoded,
        targets,
        center_range,
        config.objective,
        config.match_distance,
        target_index=selected['target_index']
    )
    if any(objective.associations[0][key] != selected[key] for key in ('query_index', 'target_index', 'label')):
        raise ValueError("Patch placement differs from the clean localization association.")
    
    return objective


def optimize_patch(
    rgb: Tensor,
    mask: Tensor,
    objective: Callable[[Tensor], Tensor],
    *,
    step_size: float = 1 / 255,
    iterations: int = 20,
    restarts: int = 1,
    random_start: bool = True,
    seed: int = 42
) -> PGDResult:
    """
    Jointly optimize fixed camera patches over the full RGB range.

    Parameters
    ----------
    rgb : Tensor
        Clean FP32 `[1, 6, 3, H, W]` observation in `[0, 1]`.
    mask : Tensor
        Fixed Boolean `[1, 6, 1, H, W]` support from `build_patch_masks`.
    objective : Callable[[Tensor], Tensor]
        Scalar callback through a frozen evaluation-mode detector and the shared
        patch objective. Hold prior temporal state fixed; never commit trials.
    step_size : float
        Sign-gradient ascent step in RGB units, before normalization.
    iterations : int
        Updates per restart; these defaults require development-data tuning.
    restarts : int
        Independent optimization attempts.
    random_start : bool
        Start with independent uniform `[0, 1]` textures inside each view mask.
    seed : int
        Local random seed.

    Returns
    -------
    PGDResult
        Best evaluated observation, including clean and final candidates. All
        outside-mask pixels remain bitwise identical. An empty mask returns
        clean RGB with `empty_mask` status. `linf` is diagnostic, not the patch
        budget: support area sets the budget. Independent view textures share
        one detector objective; no physical texture consistency is assumed.
    """
    config = PGDConfig(
        epsilon=1.0,
        step_size=step_size,
        iterations=iterations,
        restarts=restarts,
        random_start=random_start,
        cameras=tuple(CAMERA_CHANNELS),
        seed=seed
    )
    return projected_gradient_ascent(rgb, objective, config, spatial_mask=mask)
