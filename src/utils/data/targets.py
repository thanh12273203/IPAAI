from typing import Tuple

import torch
from torch import Tensor

from ..geometry.frames import invert_transform, quaternion_to_matrix
from ...configs.data_config import DataConfig
from ...contracts import PreparedTargets, RawTargets


def decode_boxes(encoded: Tensor, center_range: Tuple[float, ...]) -> Tensor:
    """
    Decode v1 targets to current-ego xyz, width, length, height, yaw.

    Parameters
    ----------
    encoded : Tensor
        Floating tensor `[..., 8]`; yaw zero points along ego +x.
    center_range : Tuple[float, ...]
        Six bounds used to normalize xyz during encoding.

    Returns
    -------
    Tensor
        `FP32` metric boxes `[..., 7]`. Dimensions are meters and yaw radians.
    """
    bounds = encoded.new_tensor(center_range, dtype=torch.float32)
    if encoded.shape[-1] != 8 or not torch.isfinite(encoded).all():
        raise ValueError("Expected finite encoded boxes with eight parameters.")
    if bounds.shape != (6,) or not torch.isfinite(bounds).all() or (bounds[3:] <= bounds[:3]).any():
        raise ValueError("Invalid center range.")

    values = encoded.float()
    dimensions = values[..., 3:6].exp()
    if not torch.isfinite(dimensions).all() or (dimensions <= 0).any():
        raise ValueError("Decoded dimensions must be finite and positive.")
    if (values[..., 6:8].norm(dim=-1) == 0).any():
        raise ValueError("Yaw sine/cosine pair cannot both be zero.")

    return torch.cat([
        values[..., :3] * (bounds[3:] - bounds[:3]) + bounds[:3],
        dimensions,
        torch.atan2(values[..., 6:7], values[..., 7:8])
    ], dim=-1)


def prepare_detection_targets(
    targets: RawTargets,
    ego_to_global: Tensor,
    config: DataConfig
) -> PreparedTargets:
    """
    Convert global annotations into filtered current-ego detection targets.

    Parameters
    ----------
    targets : Dict
        Dataset annotations with global centers, wxyz rotations, wlh sizes,
        labels, and annotation tokens. Input fields are not modified.
    ego_to_global : Tensor
        Current LiDAR-reference ego pose `[4, 4]`, mapping ego to global.
    config : DataConfig
        Defines center filtering and the v1 box encoding.

    Returns
    -------
    Dict
        Metric boxes `[N, 7]`, encoded boxes `[N, 8]`, labels, annotation tokens,
        full ego rotations `[N, 3, 3]`, and the original-length selection mask.
        Full rotations retain pitch/roll for annotation diagnostics; the
        detection representation intentionally retains only heading yaw.
    """
    centers = targets['centers_global'].float()
    sizes = targets['sizes_wlh'].float()
    labels = targets['labels']
    count = len(labels)
    if ego_to_global.shape != (4, 4):
        raise ValueError("Expected one current ego pose `[4, 4]`.")

    invert_transform(ego_to_global)
    if centers.shape != (count, 3) or sizes.shape != (count, 3):
        raise ValueError("Mismatched target center or dimension shapes.")
    if labels.shape != (count,) or labels.dtype != torch.int64 or ((labels < 0) | (labels >= 10)).any():
        raise ValueError("Invalid detection class indices.")
    if not torch.isfinite(centers).all() or not torch.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("Box centers and dimensions must be finite; dimensions must be positive.")
    if len(targets['annotation_tokens']) != count or targets['rotations_global_wxyz'].shape != (count, 4):
        raise ValueError("Mismatched annotation tokens or rotations.")

    with torch.autocast(device_type=centers.device.type, enabled=False):
        rotation = ego_to_global.float()[:3, :3]
        centers_ego = (centers - ego_to_global.float()[:3, 3]) @ rotation
        rotations = rotation.T @ quaternion_to_matrix(targets['rotations_global_wxyz'])
        if (rotations[:, :2, 0].norm(dim=-1) < 1e-6).any():
            raise ValueError("Box heading has no well-defined ground-plane yaw.")

        yaw = torch.atan2(rotations[:, 1, 0], rotations[:, 0, 0])
        bounds = centers.new_tensor(config.center_range)
        keep = ((centers_ego >= bounds[:3]) & (centers_ego < bounds[3:])).all(dim=-1)
        boxes = torch.cat([centers_ego, sizes, yaw[:, None]], dim=-1)[keep]
        encoded = torch.cat([
            (boxes[:, :3] - bounds[:3]) / (bounds[3:] - bounds[:3]),
            boxes[:, 3:6].log(), boxes[:, 6:7].sin(), boxes[:, 6:7].cos()
        ], dim=-1)

    return {
        'boxes': boxes,
        'encoded_boxes': encoded,
        'labels': labels[keep],
        'rotations_ego': rotations[keep],
        'selection_mask': keep,
        'annotation_tokens': [token for token, selected in zip(targets['annotation_tokens'], keep.tolist()) if selected]
    }
