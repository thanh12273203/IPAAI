from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

from ..models import BEVFormer
from ..contracts import BEVBatch


def temporal_detection_forward(model: BEVFormer, batch: BEVBatch) -> Dict[str, Tensor]:
    """
    Rebuild historical BEV without gradients, then predict the current frame.

    Parameters
    ----------
    model : BEVFormer
        Model on the batch device; its current train/eval mode is restored.
    batch : BEVBatch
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
        self._revision = 0

    def candidate(
        self,
        model: BEVFormer,
        batch: BEVBatch,
        detach_decoder_references: bool = True
    ) -> 'TemporalBEVCandidate':
        """
        Evaluate an observation without changing committed temporal memory.

        Parameters
        ----------
        model : BEVFormer
            Evaluation-mode model. The caller controls gradients and precision.
        batch : BEVBatch
            One chronological target with temporal image/calibration axes.
        detach_decoder_references : bool
            False retains current-frame decoder reference derivatives for an
            input attack. Previous temporal state remains fixed and detached.

        Returns
        -------
        TemporalBEVCandidate
            Predictions and proposed state. Repeated trials use the same detached
            history until `commit` is called. Only current inputs retain gradients.
        """
        if model.training:
            raise ValueError("Chronological inference requires evaluation mode.")
        if len(batch['sample_tokens']) != 1 or 'timestamps' not in batch:
            raise ValueError("Chronological inference requires one sample and timestamps.")

        scene = batch['scene_tokens'][0]
        timestamp = int(batch['timestamps'][0, -1])
        reset = scene != self.scene
        if reset:
            if scene in self.finished_scenes:
                raise ValueError("Chronological inference cannot revisit a completed scene.")
        elif timestamp <= self.timestamp:
            raise ValueError("Scene timestamps must increase strictly during inference.")
        elif 'previous_sample_token' in batch and batch['previous_sample_token'][0] != self.token:
            reset = True

        # Copies isolate committed memory and turn inference tensors into tensors
        # usable by autograd when ordinary inference precedes an attack.
        previous = None if reset or self.bev is None else self.bev.detach().clone()
        previous_pose = None if reset or self.pose is None else self.pose.detach().clone()
        pose = batch['ego_to_global'][:, -1].detach().clone()
        output, bev = model(
            images=batch['images'][:, -1],
            camera_from_ego=batch['camera_from_ego'][:, -1],
            camera_intrinsics=batch['camera_intrinsics'][:, -1],
            previous_bev=previous,
            previous_ego_to_global=previous_pose,
            current_ego_to_global=pose,
            detach_decoder_references=detach_decoder_references
        )
        return TemporalBEVCandidate(output, bev, pose, scene, batch['sample_tokens'][0], timestamp, self, self._revision)

    def commit(self, candidate: 'TemporalBEVCandidate') -> None:
        """
        Commit the chosen candidate once, detaching its state from autograd.

        Parameters
        ----------
        candidate : TemporalBEVCandidate
            Result from this state's current revision. Candidates from another
            state or an earlier revision are rejected without modifying memory.
        """
        if candidate.owner is not self or candidate.revision != self._revision:
            raise ValueError("Cannot commit a stale candidate or a candidate from another temporal state.")

        bev = candidate.bev.detach().clone()
        pose = candidate.pose.detach().clone()
        if self.scene is not None and candidate.scene != self.scene:
            self.finished_scenes.add(self.scene)

        self.bev = bev
        self.pose = pose
        self.scene = candidate.scene
        self.timestamp = candidate.timestamp
        self.token = candidate.token
        self._revision += 1

    @torch.no_grad()
    def forward(self, model: BEVFormer, batch: BEVBatch) -> Dict[str, Tensor]:
        """
        Predict and commit one chronological observation without gradients.

        Parameters
        ----------
        model : BEVFormer
            Evaluation-mode model on the batch device.
        batch : BEVBatch
            One target with temporal image/calibration axes and timestamps.

        Returns
        -------
        Dict[str, Tensor]
            Current predictions. For gradient-based trials, use `candidate`
            followed by `commit` only after choosing the final observation.
        """
        candidate = self.candidate(model, batch)
        self.commit(candidate)
        return candidate.output


@dataclass(frozen=True)
class TemporalBEVCandidate:
    """
    Proposed current-frame predictions and temporal state awaiting commitment.

    Notes
    -----
    Construct through `TemporalBEVState.candidate`. `output` and `bev` retain
    the caller's autograd graph; `pose` is detached. `owner` and `revision`
    identify the originating state version. Do not mutate candidate tensors.
    """

    output: Dict[str, Tensor]
    bev: Tensor
    pose: Tensor
    scene: str
    token: str
    timestamp: int
    owner: TemporalBEVState
    revision: int
