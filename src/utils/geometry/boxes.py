from typing import Optional, Tuple

import torch
from torch import Tensor


BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def box_corners(boxes: Tensor, rotations: Optional[Tensor] = None) -> Tensor:
    """
    Construct ego-frame corners for metric xyz/wlh/yaw boxes.

    Parameters
    ----------
    boxes : Tensor
        `[N,7]` metric boxes. Local x is length, local y width, local z height.
    rotations : Tensor, optional
        `[N,3,3]` box-local to ego rotations for full annotation pitch/roll.
        Defaults to the yaw-only rotation of the detection representation.

    Returns
    -------
    Tensor
        `[N,8,3]` FP32 corners; bottom four followed by top four.
    """
    if boxes.ndim != 2 or boxes.shape[1] != 7 or not torch.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
        raise ValueError("Expected finite `[N,7]` metric boxes with positive dimensions.")

    with torch.autocast(device_type=boxes.device.type, enabled=False):
        boxes = boxes.float()
        if rotations is None:
            cosine, sine = boxes[:, 6].cos(), boxes[:, 6].sin()
            rotations = torch.eye(3, device=boxes.device).repeat(len(boxes), 1, 1)
            rotations[:, 0, 0] = rotations[:, 1, 1] = cosine
            rotations[:, 1, 0] = sine
            rotations[:, 0, 1] = -sine

        if rotations.shape != (len(boxes), 3, 3) or not torch.isfinite(rotations).all():
            raise ValueError("Invalid box rotations.")

        signs = boxes.new_tensor(
            [
                [1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]
            ]
        )
        local = signs * boxes[:, None, [4, 3, 5]] / 2
        return local @ rotations.float().transpose(-1, -2) + boxes[:, None, :3]


def project_box_edges(
    corners_ego: Tensor,
    camera_from_ego: Tensor,
    intrinsics: Tensor,
    image_size: Tuple[int, int],
    near_depth: float = 0.1
) -> Tuple[Tensor, Tensor]:
    """
    Clip box edges at the camera near plane and project for diagnostics.

    Parameters
    ----------
    corners_ego : Tensor
        `[N,8,3]` corners in reference ego coordinates.
    camera_from_ego : Tensor
        `[C,4,4]` reference ego to camera transforms.
    intrinsics : Tensor
        `[C,3,3]` resized camera intrinsics.
    image_size : Tuple[int, int]
        Height and width; pixel segments are clipped to this viewport.
    near_depth : float
        Positive camera depth in meters used for near-plane clipping.

    Returns
    -------
    Tuple[Tensor, Tensor]
        Pixel segments `[C,N,12,2,2]` and visible-edge mask `[C,N,12]`.
        Invalid segments are zero. Crossing edges survive even when both
        original endpoints fall outside the image.
    """
    if near_depth <= 0 or not torch.isfinite(torch.tensor(near_depth)):
        raise ValueError("Near depth must be finite and positive.")
    if corners_ego.ndim != 3 or corners_ego.shape[1:] != (8, 3):
        raise ValueError("Expected `[N,8,3]` corners.")
    if camera_from_ego.ndim != 3 or camera_from_ego.shape[1:] != (4, 4):
        raise ValueError("Expected `[C,4,4]` camera transforms.")
    if intrinsics.shape != (len(camera_from_ego), 3, 3) or len(image_size) != 2 or min(image_size) < 1:
        raise ValueError("Invalid intrinsics or image size.")
    if not all(torch.isfinite(value).all() for value in (corners_ego, camera_from_ego, intrinsics)):
        raise ValueError("Box projection inputs must be finite.")

    with torch.autocast(device_type=corners_ego.device.type, enabled=False):
        camera = torch.einsum('cij,nkj->cnki', camera_from_ego.float()[:, :3, :3], corners_ego.float())
        camera = camera + camera_from_ego.float()[:, None, None, :3, 3]
        edges = torch.tensor(BOX_EDGES, device=camera.device)
        start, end = camera[:, :, edges[:, 0]], camera[:, :, edges[:, 1]]
        visible = (start[..., 2] >= near_depth) | (end[..., 2] >= near_depth)
        delta = end - start
        denominator = delta[..., 2]
        fraction = (near_depth - start[..., 2]) / torch.where(denominator != 0, denominator, 1)
        crossing = start + fraction[..., None] * delta
        start = torch.where((start[..., 2] < near_depth)[..., None], crossing, start)
        end = torch.where((end[..., 2] < near_depth)[..., None], crossing, end)
        endpoints = torch.stack([start, end], dim=-2)
        pixels = torch.einsum('cij,cnkej->cnkei', intrinsics.float(), endpoints)
        pixels = pixels[..., :2] / pixels[..., 2:3].clamp_min(near_depth)
        start, delta = pixels[..., 0, :], pixels[..., 1, :] - pixels[..., 0, :]
        lower, upper = torch.zeros_like(visible, dtype=torch.float32), torch.ones_like(visible, dtype=torch.float32)
        for axis, maximum in enumerate((image_size[1] - 1, image_size[0] - 1)):
            stationary = delta[..., axis] == 0
            denominator = torch.where(stationary, 1, delta[..., axis])
            entry = -start[..., axis] / denominator
            leave = (maximum - start[..., axis]) / denominator
            lower = torch.maximum(lower, torch.where(stationary, 0, torch.minimum(entry, leave)))
            upper = torch.minimum(upper, torch.where(stationary, 1, torch.maximum(entry, leave)))
            visible &= ~stationary | ((start[..., axis] >= 0) & (start[..., axis] <= maximum))

        visible &= lower <= upper
        segments = torch.stack([start + lower[..., None] * delta, start + upper[..., None] * delta], dim=-2)
        return torch.where(visible[..., None, None], segments, 0), visible
