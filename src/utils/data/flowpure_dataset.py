import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Tuple, Union

import numpy as np
from nuscenes.utils.splits import create_splits_scenes
from PIL import Image

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .adversarial_dataset import artifact_sha256
from .experiment_partition import load_experiment_partition
from .nuscenes_dataset import CAMERA_CHANNELS
from .nuscenes_metadata import iter_metadata_records
from .nuscenes_splits import SceneReference, resolve_official_train_scenes
from .transforms import ImagePreprocessor


class FlowPureDataset(Dataset):
    """
    Load individual clean camera keyframes without detection or temporal inputs.

    Parameters
    ----------
    dataroot : str or Path
        Installed nuScenes root with `v1.0-trainval` metadata and camera files.
    manifest_path : str or Path
        Independent 700/50/100 experiment partition or historical 30/120
        adversarial manifest. Evaluation images are never indexed here.
    split : str
        `train` selects all 700 official training scenes; `development` selects
        only the declared development scenes for fixed-noise CFM validation.
    image_size : Tuple[int, int]
        Deterministic detector resize, default `(450, 800)`. Smaller sizes are
        allowed explicitly for tests/profiling and become part of the identity.

    Notes
    -----
    Items are `(rgb, image_id)`: FP32 `[3, H, W]` RGB in `[0,1]` and the unique
    camera sample-data token. Order is scene name, annotated sample chain, then
    `CAMERA_CHANNELS`. Only camera keyframes are required; labels, ego poses,
    LiDAR and non-keyframe sweeps are neither read nor returned.
    Identity records metadata hashes and source paths/sizes/mtime, not full image
    content hashes. Source images must remain immutable during training/resume.
    """

    def __init__(
        self,
        dataroot: Union[str, Path],
        manifest_path: Union[str, Path],
        split: str = 'train',
        image_size: Tuple[int, int] = (450, 800)
    ) -> None:
        if split not in ('train', 'development'):
            raise ValueError("FlowPure split must be `train` or `development`.")

        self.dataroot = Path(dataroot).resolve()
        self.split = split
        self.transform = ImagePreprocessor(image_size)
        metadata_dir = self.dataroot / 'v1.0-trainval'
        manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
        if manifest.get('dataset_version') != 'v1.0-trainval':
            raise ValueError("FlowPure requires a trainval scene manifest.")

        scenes = list(iter_metadata_records(metadata_dir / 'scene.json'))
        by_token = {scene['token']: scene for scene in scenes}
        by_name = {scene['name']: scene for scene in scenes}
        if len(by_token) != len(scenes) or len(by_name) != len(scenes):
            raise ValueError("Scene metadata contains duplicate identities.")

        train = resolve_official_train_scenes(scenes)
        development = [SceneReference(**record) for record in manifest['development_scenes']]
        evaluation = [SceneReference(**record) for record in manifest['evaluation_scenes']]
        held_out = development + evaluation
        if manifest.get('schema_version') == 2:
            manifest = load_experiment_partition(manifest_path, self.dataroot)
            if train != manifest['train_scenes']:
                raise ValueError("Purifier training identities differ from the independent partition.")
        elif len(train) != 700 or len(development) != 30 or len(evaluation) != 120:
            raise ValueError("Expected historical 700/30/120 scenes or a versioned 700/50/100 partition.")
        if (
            len({scene.token for scene in held_out}) != 150
            or {scene.name for scene in held_out} != set(create_splits_scenes()['val'])
        ):
            raise ValueError("Development/evaluation must partition official validation scenes without overlap.")

        for scene in held_out:
            if scene.token not in by_token or by_token[scene.token]['name'] != scene.name:
                raise ValueError("Manifest scene identity differs from installed metadata.")

        self.scenes = sorted(
            [SceneReference(**record) for record in train] if split == 'train' else development,
            key=lambda scene: scene.name
        )
        selected = {scene.token for scene in self.scenes}
        samples = {}
        for sample in iter_metadata_records(metadata_dir / 'sample.json'):
            if sample['scene_token'] in selected:
                if sample['token'] in samples:
                    raise ValueError("Duplicate annotated sample token.")

                samples[sample['token']] = sample

        ordered = []
        for reference in self.scenes:
            scene = by_token[reference.token]
            token, previous, timestamp = scene['first_sample_token'], '', -1
            visited = set()
            while token:
                sample = samples.get(token)
                if (
                    sample is None or token in visited
                    or sample['scene_token'] != reference.token
                    or sample['prev'] != previous or sample['timestamp'] <= timestamp
                ):
                    raise ValueError("Invalid annotated sample chain in selected scene.")

                visited.add(token)
                ordered.append(token)
                previous, timestamp, token = token, sample['timestamp'], sample['next']

            if previous != scene['last_sample_token'] or len(visited) != scene['nbr_samples'] or not visited:
                raise ValueError("Selected scene chain is incomplete.")

        if set(ordered) != set(samples):
            raise ValueError("Selected scene contains samples outside its annotated chain.")

        sensors = {record['token']: record for record in iter_metadata_records(metadata_dir / 'sensor.json')}
        calibrations = {
            record['token']: record for record in iter_metadata_records(metadata_dir / 'calibrated_sensor.json')
        }
        cameras = {}
        image_ids = set()
        for record in iter_metadata_records(metadata_dir / 'sample_data.json'):
            if record['sample_token'] not in samples or not record['is_key_frame']:
                continue

            calibration = calibrations[record['calibrated_sensor_token']]
            sensor = sensors[calibration['sensor_token']]
            if sensor['channel'] not in CAMERA_CHANNELS:
                continue

            key = (record['sample_token'], sensor['channel'])
            if sensor['modality'] != 'camera' or key in cameras or record['token'] in image_ids:
                raise ValueError("Invalid or duplicate camera keyframe record.")

            path = (self.dataroot / record['filename']).resolve()
            if Path(record['filename']).is_absolute() or not path.is_relative_to(self.dataroot):
                raise ValueError("Camera path must remain inside the dataset root.")
            if not path.is_file():
                raise FileNotFoundError(f"Missing camera keyframe: {path}")

            cameras[key] = (record['filename'], record['token'])
            image_ids.add(record['token'])

        self.records = []
        for token in ordered:
            for channel in CAMERA_CHANNELS:
                if (token, channel) not in cameras:
                    raise ValueError(f"Missing camera keyframe `{channel}` for sample `{token}`.")

                self.records.append(cameras[(token, channel)])

        digest = hashlib.sha256()
        for filename, image_id in self.records:
            stat = (self.dataroot / filename).stat()
            digest.update(json.dumps([filename, image_id, stat.st_size, stat.st_mtime_ns]).encode())

        self.identity = {
            'type': type(self).__name__,
            'split': split,
            'scenes': [asdict(scene) for scene in self.scenes],
            'length': len(self),
            'image_size': list(self.transform.output_size),
            'resize': 'bilinear_align_corners_false_antialias_clamp_rgb',
            'source_index_sha256': digest.hexdigest(),
            'manifest_sha256': artifact_sha256(manifest_path),
            'metadata_sha256': {
                name: artifact_sha256(metadata_dir / f'{name}.json')
                for name in ('scene', 'sample', 'sensor', 'calibrated_sensor', 'sample_data')
            }
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[Tensor, str]:
        filename, image_id = self.records[index]
        with Image.open(self.dataroot / filename) as image:
            native = torch.from_numpy(np.array(image.convert('RGB'), copy=True)).permute(2, 0, 1)

        # Calibration is unused by the image-only model; reuse the frozen RGB transform.
        rgb, _ = self.transform.resize_rgb(native, torch.eye(3))
        return rgb, image_id
