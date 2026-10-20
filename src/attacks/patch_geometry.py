import math
from typing import Dict, List, Optional, Sequence, Tuple, cast

import torch
from torch import Tensor

from .localization import match_clean_targets
from ..configs import PatchPlacementConfig
from ..contracts import (
    CameraPlacement,
    PatchCandidate,
    PatchPlacement,
    PatchSelection,
    PreparedTargets
)
from ..utils.data import CAMERA_CHANNELS
from ..utils.geometry import BOX_EDGES, box_corners, transform_points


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
def enumerate_patch_candidates(
    targets: PreparedTargets,
    clean_decoded: Dict[str, Tensor],
    camera_from_ego: Tensor,
    intrinsics: Tensor,
    image_size: Tuple[int, int],
    instance_tokens: Dict[str, str],
    config: PatchPlacementConfig
) -> List[PatchCandidate]:
    """
    Match clean detections once and project every candidate into all six cameras.

    Parameters
    ----------
    targets : PreparedTargets
        Current-ego boxes, labels, unique annotation tokens, and optional full
        `rotations_ego`, in the same filtered order.
    clean_decoded : Dict[str, Tensor]
        Complete clean decoded detections, including original query indices.
    camera_from_ego : Tensor
        FP32-compatible `[6, 4, 4]` current-ego to camera transforms.
    intrinsics : Tensor
        `[6, 3, 3]` pinhole intrinsics rescaled to the current images.
    image_size : Tuple[int, int]
        Resized height and width.
    instance_tokens : Dict[str, str]
        Annotation-token to instance-token mapping.
    config : PatchPlacementConfig
        Matching distance, objective eligibility, linear scale, and near plane.
        Enumeration projects all cameras regardless of `config.cameras`.

    Returns
    -------
    List[PatchCandidate]
        Candidates sorted by annotation token, with fixed clean associations and
        per-camera placement/rejection metadata. No full image masks are allocated.
        An empty list means no qualifying clean association. Projection support
        does not establish actual visibility through occluders.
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
    associations = match_clean_targets(clean_decoded, targets, config.match_distance, config.objective == 'orientation')
    candidates = []
    with torch.autocast(device_type=device.type, enabled=False):
        corners = box_corners(targets['boxes'], targets.get('rotations_ego'))
        camera = camera_from_ego.to(device=device, dtype=torch.float32)
        intrinsic = intrinsics.to(device=device, dtype=torch.float32)
        if not torch.allclose(intrinsic[:, 2], intrinsic.new_tensor([0., 0., 1.]).expand(6, 3)):
            raise ValueError("Patch projection requires pinhole intrinsics with last row `[0, 0, 1]`.")

        for association in sorted(associations, key=lambda item: tokens[item['target_index']]):
            index = association['target_index']
            placements = {}
            points_ego = torch.cat([corners[index], targets['boxes'][index:index + 1, :3].float()])
            for camera_index, name in enumerate(CAMERA_CHANNELS):
                points_camera = transform_points(points_ego, camera[camera_index])
                placements[name] = _placement(points_camera[:-1], points_camera[-1], intrinsic[camera_index], image_size, config)

            candidates.append({
                'target': {**association, 'annotation_token': tokens[index], 'instance_token': instance_tokens[tokens[index]]},
                'placements': placements
            })

    return candidates


def _candidate_mask(
    candidate: Optional[PatchCandidate],
    cameras: Sequence[str],
    image_size: Tuple[int, int],
    device: torch.device,
    scale: float
) -> PatchPlacement:
    mask = torch.zeros((1, 6, 1, *image_size), dtype=torch.bool, device=device)
    placements = {}
    if candidate is not None:
        for index, name in enumerate(CAMERA_CHANNELS):
            placement = candidate['placements'][name] if name in cameras else {'status': 'unselected_camera'}
            placements[name] = placement.copy()
            if placement['status'] == 'placed':
                x0, y0, x1, y1 = placement['pixel_xyxy']
                if not (0 <= x0 < x1 <= image_size[1] and 0 <= y0 < y1 <= image_size[0]):
                    raise ValueError("Candidate patch bounds do not fit `image_size`.")

                mask[0, index, 0, y0:y1, x0:x1] = True

    return {
        'status': 'placed' if mask.any() else 'no_eligible_target',
        'mask': mask,
        'target': candidate['target'].copy() if candidate is not None else None,
        'placements': placements,
        'rejected_candidates': [],
        'rounding': 'floor_lower_ceil_upper_no_minimum',
        'scale': scale
    }


def select_patch_masks(
    candidates: Sequence[PatchCandidate],
    config: PatchPlacementConfig,
    image_size: Tuple[int, int],
    device: torch.device,
    policy: str = 'paired'
) -> PatchSelection:
    """
    Select a clean target independently for one declared camera experiment.

    Parameters
    ----------
    candidates : Sequence[PatchCandidate]
        All candidates from `enumerate_patch_candidates` for the same observation.
        Selection sorts annotation tokens and never uses attack outcomes.
    config : PatchPlacementConfig
        Geometry configuration used to enumerate the candidates. Camera support
        is determined by `policy`, not `config.cameras`.
    image_size : Tuple[int, int]
        Same resized height and width used during enumeration.
    device : torch.device
        Device for the selected Boolean `[1, 6, 1, H, W]` masks.
    policy : str
        `front` requires front support only. `all_cameras` requires support in any
        view. `paired` searches all candidates for front plus another view.
        `legacy_paired` checks only the first front-eligible candidate for a
        second view, preserving the historical diagnostic population.

    Returns
    -------
    PatchSelection
        Status, selected identity, and `front`, `all_cameras`, or paired
        `front`/`joint` masks. Failure statuses distinguish no clean matches,
        unavailable camera support, empty patches, and missing multi-view support.
        Both paired masks always refer to the same original clean association.
    """
    if policy not in ('front', 'all_cameras', 'paired', 'legacy_paired'):
        raise ValueError("Unknown patch selection policy.")
    if len(image_size) != 2 or any(type(value) is not int or value < 1 for value in image_size):
        raise ValueError("Image dimensions must be positive integers.")
    if not candidates:
        return {'status': 'no_clean_match', 'target': None, 'arms': {}}

    ordered = sorted(candidates, key=lambda item: item['target']['annotation_token'])
    cameras = CAMERA_CHANNELS if policy == 'all_cameras' else ('CAM_FRONT',)
    supported = [item for item in ordered if any(item['placements'][name]['status'] == 'placed' for name in cameras)]
    if not supported:
        empty = any(
            item['placements'][name]['status'] in ('empty_after_clipping', 'degenerate_projection')
            for item in ordered for name in cameras
        )
        return {'status': 'empty_patch_support' if empty else 'no_camera_support', 'target': None, 'arms': {}}

    eligible = supported
    if policy in ('paired', 'legacy_paired'):
        eligible = [
            item for item in (supported[:1] if policy == 'legacy_paired' else supported)
            if sum(value['status'] == 'placed' for value in item['placements'].values()) >= 2
        ]
        if not eligible:
            return {
                'status': 'no_multiview_support',
                'target': supported[0]['target'].copy() if policy == 'legacy_paired' else None,
                'arms': {}
            }

    selected = eligible[0]
    support = {
        'front': {'front': ('CAM_FRONT',)},
        'all_cameras': {'all_cameras': CAMERA_CHANNELS},
        'paired': {'front': ('CAM_FRONT',), 'joint': CAMERA_CHANNELS},
        'legacy_paired': {'front': ('CAM_FRONT',), 'joint': CAMERA_CHANNELS}
    }[policy]
    return {
        'status': 'eligible',
        'target': selected['target'].copy(),
        'arms': {
            name: _candidate_mask(selected, channels, image_size, device, config.scale)
            for name, channels in support.items()
        }
    }


@torch.no_grad()
def build_patch_masks(
    targets: PreparedTargets,
    clean_decoded: Dict[str, Tensor],
    camera_from_ego: Tensor,
    intrinsics: Tensor,
    image_size: Tuple[int, int],
    instance_tokens: Dict[str, str],
    config: PatchPlacementConfig,
    target_index: Optional[int] = None
) -> PatchPlacement:
    """
    Build fixed masks for the first clean-matched target in configured cameras.

    Parameters
    ----------
    targets : PreparedTargets
        Current-ego targets with aligned annotation tokens and optional rotations.
    clean_decoded : Dict[str, Tensor]
        Complete clean detections including original query indices.
    camera_from_ego : Tensor
        `[6, 4, 4]` current-ego to camera transforms.
    intrinsics : Tensor
        `[6, 3, 3]` rescaled camera intrinsics.
    image_size : Tuple[int, int]
        Resized height and width.
    instance_tokens : Dict[str, str]
        Annotation-token to instance-token mapping.
    config : PatchPlacementConfig
        Camera support, geometry, and clean matching settings.
    target_index : int, optional
        Restrict the original full matching result to this target. Never filter
        detections before matching, which can reassign nearby targets.

    Returns
    -------
    PatchPlacement
        Selected Boolean mask, identity, placements, and rejected candidates.
        This compatibility API keeps first-supported-target behavior. Use
        `enumerate_patch_candidates` and `select_patch_masks` for the explicit
        front, all-camera, and paired experiment policies.
    """
    if target_index is not None and (type(target_index) is not int or not 0 <= target_index < len(targets['boxes'])):
        raise ValueError("Patch target index is outside the prepared targets.")

    candidates = enumerate_patch_candidates(
        targets=targets,
        clean_decoded=clean_decoded,
        camera_from_ego=camera_from_ego,
        intrinsics=intrinsics,
        image_size=image_size,
        instance_tokens=instance_tokens,
        config=config
    )
    if target_index is not None:
        candidates = [item for item in candidates if item['target']['target_index'] == target_index]

    rejected = []
    selected = None
    for candidate in candidates:
        if any(candidate['placements'][name]['status'] == 'placed' for name in config.cameras):
            selected = candidate
            break

        rejected.append({
            'annotation_token': candidate['target']['annotation_token'],
            'placements': {
                name: value if name in config.cameras else {'status': 'unselected_camera'}
                for name, value in candidate['placements'].items()
            }
        })

    result = _candidate_mask(selected, config.cameras, image_size, targets['boxes'].device, config.scale)
    result['rejected_candidates'] = rejected
    return result
