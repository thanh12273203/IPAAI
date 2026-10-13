from functools import partial
from typing import Any, List, Optional, Union, cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .nuscenes_dataset import CAMERA_CHANNELS, NuScenesDataset
from .targets import prepare_detection_targets
from .transforms import ImagePreprocessor
from ..batch import move_batch
from ..geometry.frames import camera_from_reference_ego, pose_to_matrix, relative_transform
from ...configs.data_config import DataConfig
from ...contracts import BEVBatch, NuScenesSample


def _stack(values: List[Any]) -> Any:
    if isinstance(values[0], Tensor):
        return torch.stack(values)
    if isinstance(values[0], dict):
        return {key: _stack([value[key] for value in values]) for key in values[0]}

    return values


def bevformer_collate_fn(
    samples: List[NuScenesSample],
    config: Optional[DataConfig] = None
) -> BEVBatch:
    """
    Collate temporal samples and prepare FP32 calibration and box targets.

    Parameters
    ----------
    samples : List[Dict]
        Preprocessed dataset samples sharing T, image size and camera order.
    config : DataConfig, optional
        Image/history contract and target bounds. Defaults to DataConfig().

    Returns
    -------
    Dict
        Images `[B, T, 6, 3, H, W]`, `camera_from_ego` `[B, T, 6, 4, 4]`, `ego_to_global`
        `[B, T, 4, 4]`, and `previous_from_current` `[B, T, 4, 4]`. Motion is identity
        when no valid previous frame exists; `previous_valid_mask` indicates
        where recurrence can use it. Targets remain a variable-length list.
        Paths and tokens remain CPU metadata. Original pose fields are retained.
    """
    config = config or DataConfig()
    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    expected = (config.history_frames + 1, 6, 3, *config.image_size)
    for sample in samples:
        if tuple(sample['images'].shape) != expected or sample['images'].dtype != torch.float32:
            raise ValueError("Expected preprocessed FP32 images matching the data configuration.")
        if tuple(sample['camera_channels']) != CAMERA_CHANNELS:
            raise ValueError("Unexpected camera order.")
        
        mask = sample['history_valid_mask']
        if mask.shape != (config.history_frames,) or mask.dtype != torch.bool:
            raise ValueError("Invalid history mask.")
        if ((mask[:-1]) & (~mask[1:])).any():
            raise ValueError("History padding must precede valid frames.")
        if not torch.isfinite(sample['images']).all():
            raise ValueError("Images must be finite.")
        if sample['camera_intrinsics'].shape != (expected[0], 6, 3, 3):
            raise ValueError("Invalid camera intrinsic dimensions.")
        if not torch.isfinite(sample['camera_intrinsics']).all():
            raise ValueError("Camera intrinsics must be finite.")
        
        for key, leading in (
            ('ego_poses', (expected[0],)),
            ('camera_extrinsics', (expected[0], 6)),
            ('camera_ego_poses', (expected[0], 6))
        ):
            if (
                sample[key]['translation'].shape != (*leading, 3)
                or sample[key]['rotation_wxyz'].shape != (*leading, 4)
            ):
                raise ValueError(f"Invalid `{key}` dimensions.")

    batch = {key: _stack([sample[key] for sample in samples]) for key in samples[0] if key != 'targets'}
    batch['camera_channels'] = CAMERA_CHANNELS
    for singular, plural in (('sample_token', 'sample_tokens'), ('scene_token', 'scene_tokens')):
        batch[plural] = batch.pop(singular)

    ego = pose_to_matrix(**batch['ego_poses'])
    cameras = pose_to_matrix(**batch['camera_extrinsics'])
    capture_poses = pose_to_matrix(**batch['camera_ego_poses'])
    batch['ego_to_global'] = ego
    batch['camera_from_ego'] = camera_from_reference_ego(cameras, capture_poses, ego)
    batch['camera_intrinsics'] = batch['camera_intrinsics'].float()
    batch['frame_valid_mask'] = torch.cat(
        [
            batch['history_valid_mask'],
            torch.ones(len(samples), 1, dtype=torch.bool, device=ego.device)
        ],
        dim=1
    )
    previous_valid = torch.zeros_like(batch['frame_valid_mask'])
    previous_valid[:, 1:] = batch['frame_valid_mask'][:, :-1] & batch['frame_valid_mask'][:, 1:]
    motion = torch.eye(4, device=ego.device, dtype=torch.float32).expand(len(samples), expected[0], 4, 4).clone()
    if expected[0] > 1:
        relative = relative_transform(ego[:, 1:], ego[:, :-1])
        motion[:, 1:] = torch.where(previous_valid[:, 1:, None, None], relative, motion[:, 1:])

    batch['previous_from_current'] = motion
    batch['previous_valid_mask'] = previous_valid
    batch['targets'] = [
        prepare_detection_targets(sample['targets'], ego[index, -1], config)
        for index, sample in enumerate(samples)
    ]
    return cast(BEVBatch, batch)


def move_batch_to_device(batch: Any, device: Union[str, torch.device]) -> Any:
    """
    Move nested batch tensors while preserving paths, tokens, and containers.

    Parameters
    ----------
    batch : Any
        Tensor or nested dictionary/list/tuple containing tensors and metadata.
    device : str or torch.device
        Destination; FP32 geometry is not converted to the model AMP dtype.

    Returns
    -------
    Any
        Matching nested structure with tensors on the destination device.
    """
    return move_batch(
        batch,
        lambda tensor: tensor.to(device=device, non_blocking=True),
        lambda value: move_batch_to_device(value, device),
        preserve_mappings=False
    )


def build_nuscenes_dataloader(config: DataConfig, split: str = 'train') -> DataLoader:
    """
    Build a deterministic loader from an installed dataset and saved manifest.

    Parameters
    ----------
    config : DataConfig
        Serializable data settings. Save alongside the scene manifest per run.
    split : str
        Dataset split: train or validation. Only train is shuffled.

    Returns
    -------
    DataLoader
        CPU batches ready for device transfer and temporal model execution.
        Includes the final partial batch and supports Windows/WSL workers.
    """
    dataset = NuScenesDataset(
        dataroot=config.dataroot,
        manifest=config.manifest_path,
        split=split,
        history_frames=config.history_frames,
        image_transform=ImagePreprocessor(config.image_size, config.mean, config.std),
        filter_empty_boxes=config.filter_empty_boxes
    )
    return DataLoader(
        dataset=dataset,
        batch_size=config.batch_size,
        shuffle=split == 'train',
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        collate_fn=partial(bevformer_collate_fn, config=config),
        generator=torch.Generator().manual_seed(config.seed)
    )
