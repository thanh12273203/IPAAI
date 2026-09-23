from typing import Tuple

import torch
from torch import Tensor


def _finite_tensor(tensor: Tensor, shape: Tuple[int, ...], name: str) -> None:
    if (
        tensor.shape[-len(shape):] != shape
        or not torch.isfinite(tensor).all()
    ):
        raise ValueError(f"`{name}` must be finite with trailing shape `{shape}`.")


def quaternion_to_matrix(rotation_wxyz: Tensor) -> Tensor:
    """
    Convert unit wxyz quaternions to active FP32 rotation matrices.

    Parameters
    ----------
    rotation_wxyz : Tensor
        Source-to-target unit quaternions `[..., 4]`. Small unit-norm drift
        (up to 1e-3) is normalized; zero or materially non-unit values fail.

    Returns
    -------
    Tensor
        Source-to-target rotation matrices `[..., 3, 3]`.
    """
    _finite_tensor(rotation_wxyz, (4,), 'rotation_wxyz')
    with torch.autocast(device_type=rotation_wxyz.device.type, enabled=False):
        quaternion = rotation_wxyz.float()
        norm = torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
        if not torch.allclose(norm, torch.ones_like(norm), atol=1e-3, rtol=0):
            raise ValueError("Expected unit wxyz quaternions.")

        w, x, y, z = (quaternion / norm).unbind(-1)
        rotation = torch.stack(
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y),
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x),
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y)
            ),
            dim=-1
        )

    return rotation.reshape(*quaternion.shape[:-1], 3, 3)


def pose_to_matrix(translation: Tensor, rotation_wxyz: Tensor) -> Tensor:
    """
    Build a source-to-target rigid transform from nuScenes pose fields.

    Parameters
    ----------
    translation : Tensor
        Source origin in the target frame, `[..., 3]` metres.
    rotation_wxyz : Tensor
        Source-to-target unit quaternions `[..., 4]` with matching batch axes.

    Returns
    -------
    Tensor
        FP32 homogeneous matrices `[..., 4, 4]`. Sensor calibration maps
        sensor to ego; an ego pose maps ego to global.
    """
    _finite_tensor(translation, (3,), 'translation')
    if translation.shape[:-1] != rotation_wxyz.shape[:-1]:
        raise ValueError("Translation and quaternion batch dimensions must match.")
    if translation.device != rotation_wxyz.device:
        raise ValueError("Translation and quaternion must share a device.")

    rotation = quaternion_to_matrix(rotation_wxyz)
    matrix = (
        torch.eye(
            n=4,
            device=translation.device,
            dtype=torch.float32
        ).expand(
            *translation.shape[:-1],
            4,
            4
        ).clone()
    )
    matrix[..., :3, :3] = rotation
    matrix[..., :3, 3] = translation.float()
    return matrix


def invert_transform(target_from_source: Tensor) -> Tensor:
    """
    Invert a rigid source-to-target transform in FP32.

    Parameters
    ----------
    target_from_source : Tensor
        Rigid homogeneous matrices `[..., 4, 4]`.

    Returns
    -------
    Tensor
        Rigid target-to-source matrices with the same shape.
    """
    _finite_tensor(target_from_source, (4, 4), 'target_from_source')
    with torch.autocast(device_type=target_from_source.device.type, enabled=False):
        matrix = target_from_source.float()
        rotation = matrix[..., :3, :3]
        identity = torch.eye(3, device=matrix.device).expand_as(rotation)
        if not torch.allclose(
            rotation.transpose(-1, -2) @ rotation,
            identity,
            atol=1e-4
        ):
            raise ValueError("Transform rotation must be orthonormal.")

        if not torch.allclose(
            torch.linalg.det(rotation),
            torch.ones_like(matrix[..., 0, 0]),
            atol=1e-4
        ):
            raise ValueError("Transform rotation must have determinant +1.")

        if not torch.allclose(
            matrix[..., 3, :],
            matrix.new_tensor([0, 0, 0, 1]).expand_as(matrix[..., 3, :])
        ):
            raise ValueError("Expected homogeneous bottom row `[0, 0, 0, 1]`.")

        inverse = torch.zeros_like(matrix)
        inverse[..., :3, :3] = rotation.transpose(-1, -2)
        inverse[..., :3, 3] = -(rotation.transpose(-1, -2) @ matrix[..., :3, 3:4]).squeeze(-1)
        inverse[..., 3, 3] = 1

    return inverse


def transform_points(
    points_source: Tensor,
    target_from_source: Tensor
) -> Tensor:
    """
    Map points from a named source frame into a target frame in FP32.

    Parameters
    ----------
    points_source : Tensor
        Source-frame points `[..., N, 3]`. Empty N is supported.
    target_from_source : Tensor
        Rigid transforms `[..., 4, 4]`. Leading axes must broadcast with the
        point batch axes; shared points `[N, 3]` work with any transform batch.

    Returns
    -------
    Tensor
        Target-frame points `[broadcast batch axes, N, 3]` in metres.
    """
    _finite_tensor(points_source, (3,), 'points_source')
    _finite_tensor(target_from_source, (4, 4), 'target_from_source')
    if points_source.ndim < 2:
        raise ValueError("Points must have an explicit point axis `[..., N, 3]`.")
    if points_source.device != target_from_source.device:
        raise ValueError("Points and transforms must share a device.")

    with torch.autocast(device_type=points_source.device.type, enabled=False):
        matrix = target_from_source.float()
        points_target = points_source.float() @ matrix[..., :3, :3].transpose(-1, -2)
        points_target = points_target + matrix[..., None, :3, 3]

    return points_target


def relative_transform(
    source_to_global: Tensor,
    target_to_global: Tensor
) -> Tensor:
    """
    Map source to target while avoiding large global-translation cancellation.

    Parameters
    ----------
    source_to_global : Tensor
        Source-frame poses `[..., 4, 4]` in global coordinates.
    target_to_global : Tensor
        Target-frame poses with broadcastable leading axes on the same device.

    Returns
    -------
    Tensor
        FP32 source-to-target rigid matrices. Global translations are
        subtracted before rotation, preserving small local displacements.
    """
    _finite_tensor(source_to_global, (4, 4), 'source_to_global')
    if source_to_global.device != target_to_global.device:
        raise ValueError("Source and target poses must share a device.")

    with torch.autocast(
        device_type=source_to_global.device.type,
        enabled=False
    ):
        target_from_global = invert_transform(target_to_global)
        source = source_to_global.float()
        target = target_to_global.float()
        source, target = torch.broadcast_tensors(source, target)
        rotation = target_from_global[..., :3, :3]
        relative = torch.zeros_like(source)
        relative[..., :3, :3] = rotation @ source[..., :3, :3]
        relative[..., :3, 3:4] = rotation @ (source[..., :3, 3:4] - target[..., :3, 3:4])
        relative[..., 3, 3] = 1

    return relative


def camera_from_reference_ego(
    camera_to_ego: Tensor,
    camera_ego_to_global: Tensor,
    reference_ego_to_global: Tensor
) -> Tensor:
    """
    Compose reference ego -> global -> capture-time ego -> camera transforms.

    Parameters
    ----------
    camera_to_ego : Tensor
        Sensor calibration matrices `[..., N_camera, 4, 4]`.
    camera_ego_to_global : Tensor
        Capture-time ego poses with the same shape as `camera_to_ego`.
    reference_ego_to_global : Tensor
        LiDAR-time reference ego poses `[..., 4, 4]`.

    Returns
    -------
    Tensor
        FP32 reference-ego-to-camera matrices `[..., N_camera, 4, 4]`.
        Camera and reference timestamps may differ; neither pose is discarded.
    """
    if (
        camera_to_ego.shape != camera_ego_to_global.shape
        or camera_to_ego.ndim < 3
    ):
        raise ValueError("Camera calibration and capture poses must share `[..., C, 4, 4]` shape.")

    _finite_tensor(reference_ego_to_global, (4, 4), 'reference_ego_to_global')
    if not (
        camera_to_ego.device
        == camera_ego_to_global.device
        == reference_ego_to_global.device
    ):
        raise ValueError("Camera calibration and ego poses must share a device.")

    with torch.autocast(device_type=camera_to_ego.device.type, enabled=False):
        return (
            invert_transform(camera_to_ego) @ relative_transform(
                reference_ego_to_global.unsqueeze(-3),
                camera_ego_to_global
            )
        )
