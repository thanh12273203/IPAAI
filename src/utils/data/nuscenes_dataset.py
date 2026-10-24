from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .nuscenes_metadata import iter_metadata_records
from .nuscenes_splits import (
    SceneSplitManifest,
    load_scene_split_manifest,
    validate_scene_split_manifest
)
from ...contracts import NuScenesSample, RawTargets

CAMERA_CHANNELS = (
    'CAM_FRONT',
    'CAM_FRONT_RIGHT',
    'CAM_BACK_RIGHT',
    'CAM_BACK',
    'CAM_BACK_LEFT',
    'CAM_FRONT_LEFT'
)
DETECTION_CLASSES = (
    'car',
    'truck',
    'construction_vehicle',
    'bus',
    'trailer',
    'barrier',
    'motorcycle',
    'bicycle',
    'pedestrian',
    'traffic_cone'
)
_CATEGORY_TO_CLASS = {
    'vehicle.car': 'car',
    'vehicle.truck': 'truck',
    'vehicle.construction': 'construction_vehicle',
    'vehicle.bus.bendy': 'bus',
    'vehicle.bus.rigid': 'bus',
    'vehicle.trailer': 'trailer',
    'movable_object.barrier': 'barrier',
    'vehicle.motorcycle': 'motorcycle',
    'vehicle.bicycle': 'bicycle',
    'human.pedestrian.adult': 'pedestrian',
    'human.pedestrian.child': 'pedestrian',
    'human.pedestrian.construction_worker': 'pedestrian',
    'human.pedestrian.police_officer': 'pedestrian',
    'movable_object.trafficcone': 'traffic_cone'
}


class NuScenesDataset(Dataset):
    """
    Load manifest-selected nuScenes keyframes and same-scene temporal history.

    Parameters
    ----------
    dataroot : str or Path
        Dataset root containing sensor files and `v1.0-trainval` metadata.
    manifest : str or Path or SceneSplitManifest
        Persisted scene manifest or validated in-memory manifest.
    split : str
        Either `'train'` or `'validation'` (model validation).
    history_frames : int
        Number of previous annotated keyframes, from zero to three.
    image_transform : Callable, optional
        Optional callable receiving one frame's images and intrinsics and
        returning the transformed pair. Applied before temporal stacking.
    filter_empty_boxes : bool
        Exclude annotations without any LiDAR or radar points. This only filters
        labels; neither sensor is supplied to the camera model.

    Notes
    -----
    Images are native-resolution RGB uint8 tensors `[T, 6, 3, H, W]`, where
    `T = history_frames + 1`. Early samples repeat their earliest real frame on
    the left, with False entries in `history_valid_mask` `[T - 1]`. The current
    target is always last and valid. Only current-frame annotations are returned.

    Geometry is FP32 and deliberately untransformed: `camera_extrinsics` describes
    camera-sensor -> capture-time ego; `camera_ego_poses` describes capture-time
    ego -> global; `ego_poses` describes LiDAR-time reference ego -> global.
    Each pose is a dictionary of translation and `rotation_wxyz` tensors.
    Targets hold global centers, native width/length/height, and global wxyz
    orientation. Target encoding and velocity estimation belong to subsequent
    pipeline stages. With `image_transform`, images and intrinsics instead use
    that transform's output resolution and normalization.

    Construction validates selected scene chains and required keyframe paths.
    Large JSON tables are streamed; no non-keyframe sensor links are followed.

    .. References::
    Holger Caesar, Varun Bankiti, Alex H Lang, Sourabh Vora, Venice Erin Liong, Qiang Xu, Anush Krishnan, Yu Pan, Giancarlo Baldan, and Oscar Beijbom.
    [nuScenes: A Multimodal Dataset for Autonomous Driving](https://arxiv.org/abs/1903.11027).
    In *2020 IEEE/CVF conference on computer vision and pattern recognition (CVPR)*, pages 11618-11628. IEEE, 2020.
    """

    def __init__(
        self,
        dataroot: Union[str, Path],
        manifest: Union[str, Path, SceneSplitManifest],
        split: str = 'train',
        history_frames: int = 3,
        image_transform: Optional[Callable[[Tensor, Tensor], Tuple[Tensor, Tensor]]] = None,
        filter_empty_boxes: bool = True
    ) -> None:
        if split not in {'train', 'validation'}:
            raise ValueError("split must be 'train' or 'validation'.")
        if type(history_frames) is not int or not 0 <= history_frames <= 3:
            raise ValueError("history_frames must be an integer from zero to three.")

        self.manifest = (
            manifest if isinstance(manifest, SceneSplitManifest) else load_scene_split_manifest(manifest)
        )
        validate_scene_split_manifest(self.manifest)
        if self.manifest.dataset_version != 'v1.0-trainval':
            raise ValueError("NuScenesDataset requires v1.0-trainval metadata.")

        self.dataroot = Path(dataroot).resolve()
        self.metadata_dir = self.dataroot / self.manifest.dataset_version
        self.split = split
        self.history_frames = history_frames
        self.image_transform = image_transform
        if type(filter_empty_boxes) is not bool:
            raise ValueError("`filter_empty_boxes` must be Boolean.")

        self.filter_empty_boxes = filter_empty_boxes
        references = (self.manifest.train_scenes if split == 'train' else self.manifest.validation_scenes)
        scenes = self._table('scene')
        for reference in self.manifest.selected_scenes:
            scene = self._get(scenes, reference.token, 'scene')
            if scene['name'] != reference.name:
                raise ValueError(f"Manifest scene identity mismatch: {reference.token}")

        selected_tokens = {reference.token for reference in references}
        self.samples = self._table('sample', 'scene_token', selected_tokens)
        self.sample_tokens = []
        self._history = {}
        for reference in sorted(references, key=lambda scene: scene.name):
            scene = scenes[reference.token]
            tokens = self._scene_chain(scene)
            for position, token in enumerate(tokens):
                self._history[token] = tokens[max(0, position - history_frames):position]

            self.sample_tokens.extend(tokens)

        if set(self.sample_tokens) != set(self.samples):
            raise ValueError("Selected scenes contain samples outside their annotated chains.")

        sensors = self._table('sensor')
        self.calibrations = self._table('calibrated_sensor')
        self.sample_data = {}
        self._data = {token: {} for token in self.sample_tokens}
        pose_tokens = set()
        for record in iter_metadata_records(self.metadata_dir / 'sample_data.json'):
            if record['sample_token'] not in self.samples or not record['is_key_frame']:
                continue

            calibration = self._get(
                self.calibrations,
                record['calibrated_sensor_token'],
                'calibrated_sensor'
            )
            sensor = self._get(sensors, calibration['sensor_token'], 'sensor')
            channel = sensor['channel']
            if channel not in CAMERA_CHANNELS + ('LIDAR_TOP',):
                continue

            sample_data = self._data[record['sample_token']]
            if channel in sample_data or record['token'] in self.sample_data:
                raise ValueError(f"Duplicate keyframe sensor record: {record['token']}")
            if sensor['modality'] != ('lidar' if channel == 'LIDAR_TOP' else 'camera'):
                raise ValueError(f"Unexpected modality for {channel}.")

            self._sensor_path(record, channel)
            sample_data[channel] = record['token']
            self.sample_data[record['token']] = record
            pose_tokens.add(record['ego_pose_token'])

        for token, channels in self._data.items():
            missing = set(CAMERA_CHANNELS + ('LIDAR_TOP',)).difference(channels)
            if missing:
                raise ValueError(f"Sample {token} is missing keyframe channels: {sorted(missing)}")

        self.poses = self._table('ego_pose', 'token', pose_tokens)
        for token in pose_tokens:
            self._pose(self._get(self.poses, token, 'ego_pose'))

        self.annotations = {token: [] for token in self.sample_tokens}
        instance_tokens = set()
        annotation_tokens = set()
        for record in iter_metadata_records(self.metadata_dir / 'sample_annotation.json'):
            if record['sample_token'] not in self.samples:
                continue
            if record['token'] in annotation_tokens:
                raise ValueError(f"Duplicate annotation token: {record['token']}")

            annotation_tokens.add(record['token'])
            self.annotations[record['sample_token']].append(record)
            instance_tokens.add(record['instance_token'])

        instances = self._table('instance', 'token', instance_tokens)
        categories = self._table('category')
        self._instance_categories = {}
        for token in instance_tokens:
            instance = self._get(instances, token, 'instance')
            category = self._get(categories, instance['category_token'], 'category')
            self._instance_categories[token] = category['name']

    def __len__(self) -> int:
        return len(self.sample_tokens)

    @classmethod
    def from_identity(
        cls,
        identity: Dict,
        dataroot: Union[str, Path],
        image_transform: Optional[Callable[[Tensor, Tensor], Tuple[Tensor, Tensor]]] = None,
        filter_empty_boxes: bool = True
    ) -> 'NuScenesDataset':
        """
        Reconstruct a checkpoint population for chronological current-frame inference.

        Parameters
        ----------
        identity : Dict
            Saved NuScenes dataset identity, optionally wrapped in nested subset
            identities. Indices are applied from the innermost subset outward.
        dataroot : str or Path
            Installed dataset root; relocating files does not change the population.
        image_transform : Callable, optional
            Image and intrinsic preprocessing for inference.
        filter_empty_boxes : bool
            Target filtering from the checkpoint data configuration.

        Returns
        -------
        NuScenesDataset
            Dataset with exactly the selected `sample_tokens` in saved order.
            Base metadata and original previous-sample links remain available.

        Notes
        -----
        Empty selections, duplicate samples, decreasing scene timestamps and
        scene revisits are rejected. Gaps are retained for temporal-state resets.
        Legacy direct identities containing only a manifest use its validation
        split. Full identities verify base tokens and can identify either split.
        """
        selections = []
        while isinstance(identity, dict) and ('dataset' in identity or 'indices' in identity):
            if set(identity) != {'dataset', 'indices'} or not isinstance(identity['indices'], list):
                raise ValueError("Invalid subset dataset identity; require `dataset` and an `indices` list.")

            selections.append(identity['indices'])
            identity = identity['dataset']

        if not isinstance(identity, dict) or not isinstance(identity.get('manifest'), dict):
            raise ValueError("Inference requires a NuScenes dataset identity with a saved `manifest`.")
        if identity.get('type', 'NuScenesDataset') != 'NuScenesDataset':
            raise ValueError("Unsupported inference dataset type; expected `NuScenesDataset`.")
        if identity.get('filter_empty_boxes', filter_empty_boxes) != filter_empty_boxes:
            raise ValueError("Saved dataset filtering differs from the checkpoint data configuration.")

        manifest = SceneSplitManifest.from_dict(identity['manifest'])
        saved_tokens = identity.get('sample_tokens')
        if selections and saved_tokens is None:
            raise ValueError("Subset inference requires saved base `sample_tokens` to verify index meaning.")

        split = 'validation'
        if saved_tokens is not None:
            if (
                not isinstance(saved_tokens, list)
                or not saved_tokens
                or any(not isinstance(token, str) for token in saved_tokens)
            ):
                raise ValueError("Saved base `sample_tokens` must be a nonempty list of strings.")

            samples_path = Path(dataroot) / manifest.dataset_version / 'sample.json'
            first = next(
                (record for record in iter_metadata_records(samples_path) if record['token'] == saved_tokens[0]),
                None
            )
            if first is None:
                raise ValueError("Saved base sample token is absent from the installed dataset.")
            if first['scene_token'] in {scene.token for scene in manifest.train_scenes}:
                split = 'train'
            elif first['scene_token'] not in {scene.token for scene in manifest.validation_scenes}:
                raise ValueError("Saved base sample belongs to neither manifest split.")

        dataset = cls(
            dataroot,
            manifest,
            split=split,
            history_frames=0,
            image_transform=image_transform,
            filter_empty_boxes=filter_empty_boxes
        )
        if saved_tokens is not None and saved_tokens != dataset.sample_tokens:
            raise ValueError("Installed base sample population or order differs from the checkpoint.")
        if 'length' in identity and identity['length'] != len(dataset):
            raise ValueError("Installed base dataset length differs from the checkpoint.")

        tokens = dataset.sample_tokens
        for indices in reversed(selections):
            if any(type(index) is not int or not -len(tokens) <= index < len(tokens) for index in indices):
                raise ValueError("Subset indices must be integers within their immediate parent dataset bounds.")

            tokens = [tokens[index] for index in indices]

        if not tokens:
            raise ValueError("Inference requires a nonempty selected sample population.")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Chronological inference cannot contain duplicate samples.")

        visited = set()
        previous_scene, previous_timestamp = None, None
        for token in tokens:
            sample = dataset.samples[token]
            scene, timestamp = sample['scene_token'], sample['timestamp']
            if scene != previous_scene:
                if scene in visited:
                    raise ValueError("Chronological inference cannot revisit a completed scene.")

                visited.add(scene)
            elif timestamp <= previous_timestamp:
                raise ValueError("Chronological inference requires strictly increasing scene timestamps.")

            previous_scene, previous_timestamp = scene, timestamp

        # This is a freshly loaded dataset, so selecting tokens does not mutate a caller's base.
        dataset.sample_tokens = list(tokens)
        return dataset

    def __getitem__(self, index: int) -> NuScenesSample:
        """
        Load a target keyframe and masked same-scene history.

        Parameters
        ----------
        index : int
            Index in scene-name/chronological sample order.

        Returns
        -------
        NuScenesSample
            RGB images and intrinsics (optionally transformed), FP32 poses,
            current global targets, history validity, and sensor metadata.
        """
        token = self.sample_tokens[index]
        history = self._history[token][-self.history_frames:] if self.history_frames else []
        real_tokens = history + [token]
        padding = self.history_frames - len(history)
        frames = [self._load_frame(frame_token) for frame_token in real_tokens]
        frames = [frames[0]] * padding + frames
        tokens = [real_tokens[0]] * padding + real_tokens
        shapes = {tuple(frame['images'].shape) for frame in frames}
        if len(shapes) != 1:
            raise ValueError(f"Inconsistent image sizes across history for sample {token}.")

        current = frames[-1]
        return {
            'images': torch.stack([frame['images'] for frame in frames]),
            'camera_intrinsics': torch.stack([frame['intrinsics'] for frame in frames]),
            'camera_extrinsics': self._stack_poses([frame['extrinsics'] for frame in frames]),
            'camera_ego_poses': self._stack_poses([frame['camera_poses'] for frame in frames]),
            'ego_poses': self._stack_poses([frame['ego_pose'] for frame in frames]),
            'history_valid_mask': torch.tensor([False] * padding + [True] * len(history), dtype=torch.bool),
            'timestamps': torch.tensor([self.samples[item]['timestamp'] for item in tokens], dtype=torch.int64),
            'camera_timestamps': torch.tensor([frame['camera_timestamps'] for frame in frames], dtype=torch.int64),
            'ego_pose_timestamps': torch.tensor([frame['lidar']['timestamp'] for frame in frames], dtype=torch.int64),
            'targets': self._targets(token),
            'sample_token': token,
            'previous_sample_token': self.samples[token]['prev'],
            'scene_token': self.samples[token]['scene_token'],
            'frame_sample_tokens': tokens,
            'camera_channels': CAMERA_CHANNELS,
            'camera_paths': [frame['camera_paths'] for frame in frames],
            'camera_sample_data_tokens': [frame['camera_tokens'] for frame in frames],
            'lidar_path': current['lidar_path'],
            'lidar_token': current['lidar']['token'],
            'lidar_extrinsics': self._pose(self.calibrations[current['lidar']['calibrated_sensor_token']])
        }

    def _table(
        self,
        name: str,
        field: str = '',
        values: Collection[str] = ()
    ) -> Dict[str, Dict[str, Any]]:
        records = {}
        for record in iter_metadata_records(self.metadata_dir / f'{name}.json'):
            if field and record[field] not in values:
                continue

            token = record.get('token')
            if not isinstance(token, str) or not token:
                raise ValueError(f"Invalid token in {name}.")
            if token in records:
                raise ValueError(f"Duplicate token in {name}: {token}")

            records[token] = record

        return records

    @staticmethod
    def _get(records: Dict, token: str, table: str) -> Dict[str, Any]:
        if token not in records:
            raise ValueError(f"Missing {table} record: {token}")

        return records[token]

    def _scene_chain(self, scene: Dict[str, Any]) -> List[str]:
        tokens = []
        seen = set()
        token = scene['first_sample_token']
        previous = ''
        previous_timestamp = -1
        while token:
            sample = self._get(self.samples, token, 'sample')
            if token in seen:
                raise ValueError(f"Cycle in scene {scene['token']} at sample {token}.")
            if sample['scene_token'] != scene['token']:
                raise ValueError(f"Sample chain crosses scene boundary at {token}.")
            if sample['prev'] != previous:
                raise ValueError(f"Inconsistent previous sample link at {token}.")
            if sample['timestamp'] <= previous_timestamp:
                raise ValueError(f"Non-increasing sample timestamp at {token}.")

            tokens.append(token)
            seen.add(token)
            previous = token
            previous_timestamp = sample['timestamp']
            token = sample['next']

        if not tokens or tokens[-1] != scene['last_sample_token']:
            raise ValueError(f"Invalid final sample for scene {scene['token']}.")
        if len(tokens) != scene['nbr_samples']:
            raise ValueError(f"Sample count mismatch for scene {scene['token']}.")

        return tokens

    def _sensor_path(self, record: Dict[str, Any], channel: str) -> Path:
        path = (self.dataroot / record['filename']).resolve()
        if not path.is_relative_to(self.dataroot):
            raise ValueError(f"Sensor path escapes dataroot: {record['filename']}")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {channel} keyframe file for sample "
                f"{record['sample_token']} ({record['token']}): {path}"
            )

        return path

    @staticmethod
    def _tensor(value: Any, shape: Tuple[int, ...], name: str) -> Tensor:
        tensor = torch.tensor(value, dtype=torch.float32)
        if tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid `{name}`: expected finite values of shape `{shape}`.")
            
        return tensor

    @classmethod
    def _pose(cls, record: Dict[str, Any]) -> Dict[str, Tensor]:
        rotation = cls._tensor(record['rotation'], (4,), 'rotation_wxyz')
        if not torch.isclose(rotation.norm(), torch.tensor(1.0), atol=1e-3):
            raise ValueError("Expected a unit wxyz quaternion.")

        return {
            'translation': cls._tensor(record['translation'], (3,), 'translation'),
            'rotation_wxyz': rotation
        }

    @staticmethod
    def _stack_poses(poses: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        return {key: torch.stack([pose[key] for pose in poses]) for key in poses[0]}

    def _load_frame(self, token: str) -> Dict[str, Any]:
        images, intrinsics, extrinsics, camera_poses = [], [], [], []
        paths, camera_tokens, timestamps = [], [], []
        for channel in CAMERA_CHANNELS:
            record = self.sample_data[self._data[token][channel]]
            path = self._sensor_path(record, channel)
            with Image.open(path) as image:
                if image.size != (record['width'], record['height']):
                    raise ValueError(f"Image dimensions disagree with metadata: {path}")

                rgb = np.array(image.convert('RGB'), copy=True)

            images.append(torch.from_numpy(rgb).permute(2, 0, 1))
            calibration = self.calibrations[record['calibrated_sensor_token']]
            intrinsics.append(self._tensor(calibration['camera_intrinsic'], (3, 3), 'intrinsics'))
            extrinsics.append(self._pose(calibration))
            camera_poses.append(self._pose(self.poses[record['ego_pose_token']]))
            paths.append(str(path))
            camera_tokens.append(record['token'])
            timestamps.append(record['timestamp'])

        if len({tuple(image.shape) for image in images}) != 1:
            raise ValueError(f"Inconsistent camera image sizes for sample {token}.")

        lidar = self.sample_data[self._data[token]['LIDAR_TOP']]
        frame_images = torch.stack(images)
        frame_intrinsics = torch.stack(intrinsics)
        if self.image_transform is not None:
            frame_images, frame_intrinsics = self.image_transform(frame_images, frame_intrinsics)

        return {
            'images': frame_images,
            'intrinsics': frame_intrinsics,
            'extrinsics': self._stack_poses(extrinsics),
            'camera_poses': self._stack_poses(camera_poses),
            'ego_pose': self._pose(self.poses[lidar['ego_pose_token']]),
            'camera_paths': paths,
            'camera_tokens': camera_tokens,
            'camera_timestamps': timestamps,
            'lidar': lidar,
            'lidar_path': str(self._sensor_path(lidar, 'LIDAR_TOP'))
        }

    def _targets(self, token: str) -> RawTargets:
        centers, sizes, rotations, labels, tokens = [], [], [], [], []
        for annotation in sorted(self.annotations[token], key=lambda record: record['token']):
            category = self._instance_categories[annotation['instance_token']]
            detection_class = _CATEGORY_TO_CLASS.get(category)
            if detection_class is None:
                continue

            if self.filter_empty_boxes:
                counts = [annotation.get(name) for name in ('num_lidar_pts', 'num_radar_pts')]
                if any(type(count) is not int or count < 0 for count in counts):
                    raise ValueError("Annotation sensor-point counts must be nonnegative integers.")
                if sum(counts) == 0:
                    continue

            pose = self._pose(annotation)
            size = self._tensor(annotation['size'], (3,), 'box size_wlh')
            if (size <= 0).any():
                raise ValueError(f"Non-positive box dimensions: {annotation['token']}")

            centers.append(pose['translation'])
            rotations.append(pose['rotation_wxyz'])
            sizes.append(size)
            labels.append(DETECTION_CLASSES.index(detection_class))
            tokens.append(annotation['token'])

        return {
            'centers_global': (torch.stack(centers) if centers else torch.empty(0, 3, dtype=torch.float32)),
            'sizes_wlh': (torch.stack(sizes) if sizes else torch.empty(0, 3, dtype=torch.float32)),
            'rotations_global_wxyz': (torch.stack(rotations) if rotations else torch.empty(0, 4, dtype=torch.float32)),
            'labels': torch.tensor(labels, dtype=torch.int64),
            'annotation_tokens': tokens
        }
