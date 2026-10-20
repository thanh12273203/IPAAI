from typing import Dict, List, NotRequired, Optional, Tuple, TypedDict, Union

from torch import Tensor


JSONValue = Union[None, bool, int, float, str, List['JSONValue'], Dict[str, 'JSONValue']]


class RawTargets(TypedDict):
    centers_global: Tensor
    sizes_wlh: Tensor
    rotations_global_wxyz: Tensor
    labels: Tensor
    annotation_tokens: List[str]


class DetectionInput(TypedDict):
    boxes: Tensor
    labels: Tensor
    scores: NotRequired[Tensor]
    query_indices: NotRequired[Tensor]
    velocities: NotRequired[Tensor]
    attributes: NotRequired[List[str]]


DetectionData = Union[DetectionInput, Dict[str, Tensor]]

class PreparedTargets(DetectionInput):
    rotations_ego: Tensor
    annotation_tokens: List[str]
    encoded_boxes: Tensor
    selection_mask: Tensor


class NuScenesSample(TypedDict):
    images: Tensor
    camera_intrinsics: Tensor
    camera_extrinsics: Dict[str, Tensor]
    camera_ego_poses: Dict[str, Tensor]
    ego_poses: Dict[str, Tensor]
    history_valid_mask: Tensor
    targets: RawTargets
    sample_token: str
    scene_token: str
    camera_channels: Tuple[str, ...]
    lidar_path: str
    timestamps: Tensor
    camera_timestamps: Tensor
    ego_pose_timestamps: Tensor
    previous_sample_token: str
    frame_sample_tokens: List[str]
    camera_paths: List[List[str]]
    camera_sample_data_tokens: List[List[str]]
    lidar_token: str
    lidar_extrinsics: Dict[str, Tensor]


class BEVBatch(TypedDict):
    images: Tensor
    camera_intrinsics: Tensor
    camera_from_ego: Tensor
    ego_to_global: Tensor
    targets: List[PreparedTargets]
    sample_tokens: List[str]
    scene_tokens: List[str]
    timestamps: Tensor
    history_valid_mask: Tensor
    frame_valid_mask: Tensor
    previous_valid_mask: Tensor
    previous_from_current: Tensor
    previous_sample_token: List[str]
    camera_channels: Tuple[str, ...]
    camera_extrinsics: Dict[str, Tensor]
    camera_ego_poses: Dict[str, Tensor]
    ego_poses: Dict[str, Tensor]
    camera_paths: List[List[List[str]]]
    camera_sample_data_tokens: List[List[List[str]]]
    camera_timestamps: Tensor
    ego_pose_timestamps: Tensor
    frame_sample_tokens: List[List[str]]
    lidar_path: List[str]
    lidar_token: List[str]
    lidar_extrinsics: Dict[str, Tensor]


class AttackTraceEntry(TypedDict):
    restart: int
    iteration: int
    objective: float


class TargetAssociation(TypedDict):
    query_index: int
    target_index: int
    label: int


class PatchTarget(TargetAssociation):
    annotation_token: str
    instance_token: str


class CameraPlacement(TypedDict):
    status: str
    projected_box_xyxy: NotRequired[List[float]]
    projected_center_xy: NotRequired[List[float]]
    near_plane_clipped: NotRequired[bool]
    requested_xyxy: NotRequired[List[int]]
    pixel_xyxy: NotRequired[List[int]]
    clipped: NotRequired[bool]
    pixel_area: NotRequired[int]
    image_area_fraction: NotRequired[float]
    unclipped_relative_area: NotRequired[float]


class RejectedPatchTarget(TypedDict):
    annotation_token: str
    placements: Dict[str, CameraPlacement]


class PatchCandidate(TypedDict):
    target: PatchTarget
    placements: Dict[str, CameraPlacement]


class PatchPlacement(TypedDict):
    status: str
    mask: Tensor
    target: Optional[PatchTarget]
    placements: Dict[str, CameraPlacement]
    rejected_candidates: List[RejectedPatchTarget]
    rounding: str
    scale: float


class PatchSelection(TypedDict):
    status: str
    target: Optional[PatchTarget]
    arms: Dict[str, PatchPlacement]


class LocalizationTargetResult(TargetAssociation):
    survived: bool
    final_query_index: Optional[int]
    translation_error_m: Optional[float]
    orientation_error_rad: Optional[float]
    annotation_token: NotRequired[str]
    instance_token: NotRequired[str]


class LocalizationReport(TypedDict):
    num_targets: int
    survivors: int
    targets: List[LocalizationTargetResult]


class LocalizationSummary(TypedDict):
    eligible_targets: int
    survivors: int
    disappeared: int
    survival_rate: Optional[float]
    mean_survivor_translation_error_m: Optional[float]
    mean_survivor_orientation_error_rad: Optional[float]
    num_translation_error_m_observations: int
    num_orientation_error_rad_observations: int


class DetectionErrors(TypedDict):
    mATE: Optional[float]
    mASE: Optional[float]
    mAOE: Optional[float]
    mAVE: Optional[float]
    mAAE: Optional[float]


class ClassMetrics(DetectionErrors):
    AP: float
    AP_by_distance: Dict[float, float]


class DetectionMetrics(DetectionErrors):
    mAP: float
    NDS: Optional[float]
    per_class: Dict[str, ClassMetrics]
    num_samples: int
    protocol: str
    config: Dict[str, JSONValue]


class OfficialDetectionMetrics(TypedDict):
    mean_ap: float
    nd_score: float
    label_aps: Dict[str, Dict[str, float]]
    mean_dist_aps: Dict[str, float]
    label_tp_errors: Dict[str, Dict[str, float]]
    tp_errors: Dict[str, float]
    tp_scores: Dict[str, float]
    eval_time: float
    cfg: Dict[str, JSONValue]
    meta: NotRequired[Dict[str, JSONValue]]


class DeviceMemoryReport(TypedDict):
    rank: int
    device: str
    peak_allocated_mib: float
    peak_reserved_mib: float
    name: NotRequired[str]
    total_mib: NotRequired[float]
    free_mib: NotRequired[float]


class RuntimeDeviceReport(TypedDict):
    initial: DeviceMemoryReport
    training: DeviceMemoryReport
    validation: DeviceMemoryReport
    train_sample_tokens: List[str]


class RuntimeEstimate(TypedDict):
    remaining_micro_batches_per_rank: int
    remaining_optimizer_updates: int
    remaining_validation_passes: int
    world_size: int
    torch_num_threads: int
    dataloader_workers_per_rank: int
    per_gpu_batch_size: int
    gradient_accumulation_steps: int
    effective_batch_size: int
    train_samples: int
    validation_samples: int
    warmup_updates: int
    measured_updates: int
    update_seconds: List[float]
    mean_update_seconds: float
    seconds_per_micro_batch: float
    validation_samples_measured: int
    seconds_per_validation_sample: float
    estimated_training_hours: float
    estimated_validation_hours: float
    estimated_remaining_hours: float
    p90_training_scenario_hours: float
    amp_skipped_updates: int
    devices: List[RuntimeDeviceReport]
    benchmark_wall_seconds: float
    limitations: str
    startup_and_probe_hours: NotRequired[float]
    estimated_total_hours: NotRequired[float]
    wall_time_budget_hours: NotRequired[Optional[float]]
    within_budget: NotRequired[Optional[bool]]


class WorkflowStatus(TypedDict):
    status: str
    stage: str
    evaluation_run: str
    frozen_config: NotRequired[str]
    replay_report: NotRequired[str]
    error: NotRequired[str]


class DistributionSummary(TypedDict):
    values: List[float]
    mean: float
    std: float
    min: float
    max: float
