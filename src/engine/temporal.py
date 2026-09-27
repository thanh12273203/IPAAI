from typing import Any, Dict

import torch
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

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
    # History never enters the DDP reducer or its buffer-broadcast collectives.
    history_model = model.module if isinstance(model, DistributedDataParallel) else model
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
                _, previous = history_model(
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


class TemporalBEVState:
    """
    Carry inference BEV through chronological frames, resetting at scene changes.

    Notes
    -----
    Create a new instance for every evaluation pass. Batches must contain one
    frame target, with timestamps and scene/sample tokens. A gap in the sample
    chain resets memory; repeated or decreasing timestamps are rejected.
    State tensors are detached and only the current scene remains on device.
    """

    def __init__(self) -> None:
        self.bev = None
        self.pose = None
        self.scene = None
        self.token = None
        self.timestamp = None
        self.finished_scenes = set()

    @torch.no_grad()
    def forward(self, model: BEVFormer, batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """
        Predict the current frame and commit its BEV for the next frame.

        Parameters
        ----------
        model : BEVFormer
            Evaluation-mode model on the batch device.
        batch : Dict[str, Any]
            One target with temporal image/calibration axes and timestamps.

        Returns
        -------
        Dict[str, Tensor]
            Current detections and BEV features without an autograd graph.
        """
        if model.training:
            raise ValueError("Chronological inference requires evaluation mode.")
        if len(batch['sample_tokens']) != 1 or 'timestamps' not in batch:
            raise ValueError("Chronological inference requires one sample and timestamps.")

        scene = batch['scene_tokens'][0]
        timestamp = int(batch['timestamps'][0, -1])
        if scene != self.scene:
            if scene in self.finished_scenes:
                raise ValueError("Chronological inference cannot revisit a completed scene.")
            if self.scene is not None:
                self.finished_scenes.add(self.scene)

            self.bev = None
            self.pose = None
        elif timestamp <= self.timestamp:
            raise ValueError("Scene timestamps must increase strictly during inference.")
        elif 'previous_sample_token' in batch and batch['previous_sample_token'][0] != self.token:
            self.bev = None
            self.pose = None

        pose = batch['ego_to_global'][:, -1]
        output, bev = model(
            images=batch['images'][:, -1],
            camera_from_ego=batch['camera_from_ego'][:, -1],
            camera_intrinsics=batch['camera_intrinsics'][:, -1],
            previous_bev=self.bev,
            previous_ego_to_global=self.pose,
            current_ego_to_global=pose
        )
        self.bev = bev.detach()
        self.pose = pose.detach()
        self.scene = scene
        self.timestamp = timestamp
        self.token = batch['sample_tokens'][0]
        return output
