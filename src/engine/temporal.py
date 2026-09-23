from typing import Any, Dict

import torch
from torch import Tensor

from ..models import BEVFormer


def temporal_detection_forward(model: BEVFormer, batch: Dict[str, Any]) -> Dict[str, Tensor]:
    """
    Rebuild historical BEV without gradients, then predict the current frame.

    Parameters
    ----------
    model : BEVFormer
        Model on the batch device; its current train/eval mode is restored.
    batch : Dict[str, Any]
        Collated temporal batch with images, calibration, poses and reset masks.

    Returns
    -------
    Dict[str, Tensor]
        Current-frame predictions with the caller's gradient context. Historical
        execution uses evaluation mode and no gradients, without caching stale
        states across optimizer updates. Only current-frame features backpropagate.
    """
    previous = None
    training = model.training
    model.eval()
    try:
        # Do not populate an outer autocast cache with no-gradient weight casts
        # that could subsequently be reused by the differentiable current frame.
        device_type = batch['images'].device.type
        with torch.no_grad(), torch.autocast(
            device_type=device_type,
            dtype=torch.get_autocast_dtype(device_type),
            enabled=torch.is_autocast_enabled(device_type),
            cache_enabled=False
        ):
            for frame in range(batch['images'].shape[1] - 1):
                _, previous = model(
                    images=batch['images'][:, frame],
                    camera_from_ego=batch['camera_from_ego'][:, frame],
                    camera_intrinsics=batch['camera_intrinsics'][:, frame],
                    previous_bev=previous,
                    previous_ego_to_global=None if frame == 0 else batch['ego_to_global'][:, frame - 1],
                    current_ego_to_global=batch['ego_to_global'][:, frame],
                    history_valid_mask=batch['previous_valid_mask'][:, frame],
                    only_bev=True
                )
    finally:
        model.train(training)

    predictions, _ = model(
        images=batch['images'][:, -1],
        camera_from_ego=batch['camera_from_ego'][:, -1],
        camera_intrinsics=batch['camera_intrinsics'][:, -1],
        previous_bev=previous,
        previous_ego_to_global=None if previous is None else batch['ego_to_global'][:, -2],
        current_ego_to_global=batch['ego_to_global'][:, -1],
        history_valid_mask=batch['previous_valid_mask'][:, -1]
    )
    return predictions


