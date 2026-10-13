import math
from typing import Dict, Tuple, cast

import torch
from torch import Tensor

from .localization import match_clean_targets
from ..configs import PatchPlacementConfig
from ..utils.data import CAMERA_CHANNELS
from ..utils.geometry import BOX_EDGES, box_corners, transform_points
from ..contracts import CameraPlacement, PatchPlacement, PreparedTargets


def _placement(
    corners_camera: Tensor,
    center_camera: Tensor,
    intrinsic: Tensor,
    size: Tuple[int, int],
    config: PatchPlacementConfig
) -> CameraPlacement:
    if float(center_camera[2]) < config.near_depth:
        return {'status': 'center_behind_near_plane'}

    points = [point for point in corners_camera if float(point[2]) >= config.near_depth]
    for first, second in BOX_EDGES:
        start, end = corners_camera[first], corners_camera[second]
        if (float(start[2]) < config.near_depth) != (float(end[2]) < config.near_depth):
            fraction = (config.near_depth - start[2]) / (end[2] - start[2])
            points.append(start + fraction * (end - start))

    projected = torch.stack(points) @ intrinsic.T
    pixels = projected[:, :2] / projected[:, 2:3]
    center = intrinsic @ center_camera
    center = center[:2] / center[2]
    if not torch.isfinite(pixels).all() or not torch.isfinite(center).all():
        raise ValueError("Nonfinite patch projection.")

    lower, upper = pixels.amin(dim=0), pixels.amax(dim=0)
    height, width = size
    rectangle = [float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])]
    metadata = {
        'projected_box_xyxy': rectangle,
        'projected_center_xy': center.tolist(),
        'near_plane_clipped': bool((corners_camera[:, 2] < config.near_depth).any())
    }
    if upper[0] <= 0 or upper[1] <= 0 or lower[0] >= width or lower[1] >= height:
        return CameraPlacement(**metadata, status='box_outside_image')

    extent = (upper - lower) * config.scale
    if (extent <= 0).any():
        return CameraPlacement(**metadata, status='degenerate_projection')

    first, last = center - extent / 2, center + extent / 2
    requested = [math.floor(float(first[0])), math.floor(float(first[1])), math.ceil(float(last[0])), math.ceil(float(last[1]))]
    clipped = [
        max(0, min(width, requested[0])), max(0, min(height, requested[1])),
        max(0, min(width, requested[2])), max(0, min(height, requested[3]))
    ]
    area = max(0, clipped[2] - clipped[0]) * max(0, clipped[3] - clipped[1])
    return cast(CameraPlacement, {
        **metadata,
        'status': 'placed' if area else 'empty_after_clipping',
        'requested_xyxy': requested,
        'pixel_xyxy': clipped,
        'clipped': requested != clipped,
        'pixel_area': area,
        'image_area_fraction': area / (height * width),
        'unclipped_relative_area': config.scale**2
    })


@torch.no_grad()
def build_patch_masks(
    targets: PreparedTargets,
    clean_decoded: Dict[str, Tensor],
    camera_from_ego: Tensor,
    intrinsics: Tensor,
    image_size: Tuple[int, int],
    instance_tokens: Dict[str, str],
    config: PatchPlacementConfig
) -> PatchPlacement:
    """
    Select one clean-detected object and create fixed synchronized camera masks.

    Parameters
    ----------
    targets : Dict
        Prepared current-ego boxes, labels, annotation tokens, and optional full
        `rotations_ego`. Geometry and IDs must follow the same filtered order.
    clean_decoded : Dict[str, Tensor]
        Clean thresholded detections including original query indices.
    camera_from_ego : Tensor
        `[6, 4, 4]` current reference-ego to camera transforms.
    intrinsics : Tensor
        `[6, 3, 3]` intrinsics already scaled to the resized image dimensions.
    image_size : Tuple[int, int]
        Resized height and width. Pixel bounds are half-open `[x0, y0, x1, y1]`.
    instance_tokens : Dict[str, str]
        Annotation-token to instance-token mapping from nuScenes metadata. This
        explicit lookup avoids changing the existing dataset/replay contract.
    config : PatchPlacementConfig
        Camera support, linear size, near plane, matching distance, and objective.

    Returns
    -------
    Dict
        Boolean `mask` shaped `[1, 6, 1, H, W]`, selected target identity and clean
        query association, per-camera placements, and rejected candidate reasons.
        Empty eligibility returns a zero mask and `no_eligible_target` status.

    Notes
    -----
    Selection sorts clean-associated candidates by annotation token. An object is eligible if at least one configured
    camera has a nonempty mask. All configured eligible views use that same 3D
    object; unselected cameras remain empty. Projection uses FP32 near-plane
    clipping and the unclipped projected box extent, including full annotation
    rotation when supplied. A projected center behind the near plane is rejected.
    Rectangle intersection does not establish visibility through occluders.
    Masks are detached and must remain fixed during subsequent optimization.
    """
    if len(image_size) != 2 or any(type(value) is not int or value < 1 for value in image_size):
        raise ValueError("Image dimensions must be positive integers.")
    if camera_from_ego.shape != (6, 4, 4) or intrinsics.shape != (6, 3, 3):
        raise ValueError("Expected camera transforms `[6, 4, 4]` and intrinsics `[6, 3, 3]`.")
    if not torch.isfinite(camera_from_ego).all() or not torch.isfinite(intrinsics).all():
        raise ValueError("Camera geometry must be finite.")
    if any(camera not in CAMERA_CHANNELS for camera in config.cameras):
        raise ValueError("Unknown patch camera name.")

    tokens = targets['annotation_tokens']
    if len(tokens) != len(targets['boxes']) or len(set(tokens)) != len(tokens):
        raise ValueError("Annotation tokens must be unique and aligned with target boxes.")
    if any(not token or not instance_tokens.get(token) for token in tokens):
        raise ValueError("Every target requires annotation and instance tokens.")

    device = targets['boxes'].device
    mask = torch.zeros((1, 6, 1, *image_size), dtype=torch.bool, device=device)
    associations = match_clean_targets(clean_decoded, targets, config.match_distance, config.objective == 'orientation')
    with torch.autocast(device_type=device.type, enabled=False):
        corners = box_corners(targets['boxes'], targets.get('rotations_ego'))
        camera = camera_from_ego.to(device=device, dtype=torch.float32)
        intrinsic = intrinsics.to(device=device, dtype=torch.float32)
        if not torch.allclose(intrinsic[:, 2], intrinsic.new_tensor([0., 0., 1.]).expand(6, 3)):
            raise ValueError("Patch projection requires pinhole intrinsics with last row `[0, 0, 1]`.")

        rejected = []
        for association in sorted(associations, key=lambda item: tokens[item['target_index']]):
            index = association['target_index']
            placements = {}
            for camera_index, name in enumerate(CAMERA_CHANNELS):
                if name not in config.cameras:
                    placements[name] = {'status': 'unselected_camera'}
                    continue

                points_ego = torch.cat([corners[index], targets['boxes'][index:index + 1, :3].float()])
                points_camera = transform_points(points_ego, camera[camera_index])
                placements[name] = _placement(points_camera[:-1], points_camera[-1], intrinsic[camera_index], image_size, config)

            if not any(item['status'] == 'placed' for item in placements.values()):
                rejected.append({'annotation_token': tokens[index], 'placements': placements})
                continue

            for camera_index, name in enumerate(CAMERA_CHANNELS):
                placement = placements[name]
                if placement['status'] == 'placed':
                    x0, y0, x1, y1 = placement['pixel_xyxy']
                    mask[0, camera_index, 0, y0:y1, x0:x1] = True

            return {
                'status': 'placed',
                'mask': mask,
                'target': {**association, 'annotation_token': tokens[index], 'instance_token': instance_tokens[tokens[index]]},
                'placements': placements,
                'rejected_candidates': rejected,
                'rounding': 'floor_lower_ceil_upper_no_minimum',
                'scale': config.scale
            }

    return {
        'status': 'no_eligible_target',
        'mask': mask,
        'target': None,
        'placements': {},
        'rejected_candidates': rejected,
        'rounding': 'floor_lower_ceil_upper_no_minimum',
        'scale': config.scale
    }
