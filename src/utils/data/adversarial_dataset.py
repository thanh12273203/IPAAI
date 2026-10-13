import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .nuscenes_dataset import CAMERA_CHANNELS, NuScenesDataset
from ...contracts import NuScenesSample


def artifact_sha256(path: Union[str, Path]) -> str:
    """
    Hash a persisted artifact or source image without loading it into memory.

    Parameters
    ----------
    path : str or Path
        Existing file.

    Returns
    -------
    str
        SHA256 hexadecimal digest.
    """
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def observation_fingerprint(sample: NuScenesSample) -> str:
    """
    Fingerprint resized RGB, geometry, targets, and temporal sample identities.

    Parameters
    ----------
    sample : NuScenesSample
        Current-frame dataset sample before normalization.

    Returns
    -------
    str
        Digest independent of dataset relocation and dictionary insertion order.
    """
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if isinstance(value, Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value):
                digest.update(key.encode())
                update(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(str(len(value)).encode())
            for item in value:
                update(item)
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())

    for key in (
        'images', 'camera_intrinsics', 'camera_extrinsics', 'camera_ego_poses',
        'ego_poses', 'timestamps', 'camera_timestamps', 'ego_pose_timestamps',
        'sample_token', 'scene_token', 'previous_sample_token', 'camera_channels',
        'camera_sample_data_tokens', 'targets'
    ):
        update({key: sample.get(key)})

    return digest.hexdigest()


def _safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Attack artifact path escapes its corpus directory.")

    return path


def save_adversarial_observation(
    root: Union[str, Path],
    sample: NuScenesSample,
    observations: Dict[str, Tensor],
    cameras: List[str],
    epsilon: float,
    metadata: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Persist FP32 deltas with sparse roundoff corrections for exact RGB replay.

    Parameters
    ----------
    root : str or Path
        Corpus root; dedicated scene files may be regenerated after interruption.
    sample : NuScenesSample
        Clean current-frame resized RGB sample with source camera paths/tokens.
    observations : Dict[str, Tensor]
        `pgd` and `random_noise` RGB tensors shaped `[1, 6, 3, H, W]`.
    cameras : List[str]
        Explicit camera ordering for saved deltas; all others remain unchanged.
    epsilon : float
        RGB Linf budget, checked with a 1e-7 FP32 roundoff tolerance.
    metadata : Dict[str, Any]
        Attack status, seed, interval, selected candidate, and objective trace.

    Returns
    -------
    Dict[str, Any]
        Replay record including source and perturbation hashes and provenance.
    """
    root = Path(root)
    indices = [CAMERA_CHANNELS.index(camera) for camera in cameras]
    if len(set(indices)) != len(indices) or not indices:
        raise ValueError("Saved camera support must be nonempty and unique.")

    clean = sample['images'].detach().cpu()
    if clean.ndim != 5 or clean.shape[:3] != (1, 6, 3) or clean.dtype != torch.float32:
        raise ValueError("Replay requires current-frame FP32 RGB `[1, 6, 3, H, W]`.")

    if not torch.isfinite(clean).all() or clean.min() < 0 or clean.max() > 1:
        raise ValueError("Clean source RGB must be finite and in [0, 1].")
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("Replay budget must be finite and within [0, 1].")

    arrays = {}
    for arm in ('pgd', 'random_noise'):
        observed = observations[arm].detach().cpu()
        if observed.shape != clean.shape or observed.dtype != torch.float32:
            raise ValueError("Attack RGB shape/dtype must match clean RGB.")
        if not torch.isfinite(observed).all() or observed.min() < 0 or observed.max() > 1:
            raise ValueError("Attack RGB must be finite and in [0, 1].")
        if (observed - clean).abs().max() > epsilon + 1e-7:
            raise ValueError("Attack exceeds the declared RGB budget.")

        others = [index for index in range(6) if index not in indices]
        if not torch.equal(observed[:, others], clean[:, others]):
            raise ValueError("Attack modified an unselected camera.")

        delta = (observed - clean)[0, indices]
        reconstructed = clean[0, indices] + delta
        residual = (observed[0, indices] - reconstructed).flatten()
        locations = residual.nonzero().flatten()
        repaired = reconstructed.flatten().clone()
        repaired[locations] += residual[locations]
        if not torch.equal(repaired.reshape(reconstructed.shape), observed[0, indices]):
            raise ValueError("Sparse roundoff correction did not preserve exact RGB.")

        arrays[arm] = delta.numpy()
        arrays[arm + '_roundoff_indices'] = locations.numpy()
        arrays[arm + '_roundoff_values'] = residual[locations].numpy()

    scene, token = sample['scene_token'], sample['sample_token']
    relative = str(Path('perturbations') / scene / f'{token}.npz')
    path = _safe_path(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)

    temporary.replace(path)
    return {
        **metadata,
        'sample_token': token,
        'scene_token': scene,
        'timestamp': int(sample['timestamps'][-1]),
        'previous_sample_token': sample['previous_sample_token'],
        'observation_sha256': observation_fingerprint(sample),
        'source_image_sha256': [artifact_sha256(path) for path in sample['camera_paths'][-1]],
        'camera_sample_data_tokens': sample['camera_sample_data_tokens'][-1],
        'delta_path': relative,
        'delta_sha256': artifact_sha256(path),
        'cameras': cameras,
        'epsilon': epsilon,
        'roundoff_tolerance': 1e-7,
        'delta_encoding': 'fp32_sparse_roundoff_v2'
    }


def replay_adversarial_observation(
    root: Union[str, Path],
    sample: NuScenesSample,
    record: Dict[str, Any],
    arm: str = 'pgd'
) -> NuScenesSample:
    """
    Reconstruct attacked RGB only after verifying source and artifact provenance.

    Parameters
    ----------
    root : str or Path
        Corpus directory containing perturbations.
    sample : NuScenesSample
        Deterministically resized clean sample, not normalized images.
    record : Dict[str, Any]
        Saved per-frame replay record.
    arm : str
        `pgd` or `random_noise`.

    Returns
    -------
    NuScenesSample
        New sample with reconstructed RGB. Other fields and the input stay intact.
    """
    if arm not in ('pgd', 'random_noise'):
        raise ValueError("Replay arm must be pgd or random_noise.")
    if sample['sample_token'] != record['sample_token'] or sample['scene_token'] != record['scene_token']:
        raise ValueError("Replay sample identity does not match.")
    if observation_fingerprint(sample) != record['observation_sha256']:
        raise ValueError("Replay RGB, geometry, targets, or temporal provenance changed.")
    if [artifact_sha256(path) for path in sample['camera_paths'][-1]] != record['source_image_sha256']:
        raise ValueError("Replay source image hash mismatch.")

    path = _safe_path(Path(root), record['delta_path'])
    if artifact_sha256(path) != record['delta_sha256']:
        raise ValueError("Perturbation artifact hash mismatch.")

    if not math.isfinite(record['epsilon']) or not 0 <= record['epsilon'] <= 1:
        raise ValueError("Replay budget must be finite and within [0, 1].")

    clean = sample['images']
    indices = [CAMERA_CHANNELS.index(camera) for camera in record['cameras']]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Invalid replay camera support.")

    with np.load(path, allow_pickle=False) as archive:
        array = archive[arm]
        if array.dtype != np.float32 or array.shape != (len(indices), 3, *clean.shape[-2:]):
            raise ValueError("Perturbation shape or dtype differs from the declared camera support.")

        delta = torch.from_numpy(array.copy()).to(clean.device)
        encoding = record.get('delta_encoding', 'fp32_v1')
        if encoding not in ('fp32_v1', 'fp32_sparse_roundoff_v2'):
            raise ValueError("Unknown perturbation encoding.")

        locations, correction = None, None
        if encoding == 'fp32_sparse_roundoff_v2':
            positions, values = archive[arm + '_roundoff_indices'], archive[arm + '_roundoff_values']
            if positions.dtype != np.int64 or values.dtype != np.float32 or positions.ndim != 1 or values.shape != positions.shape:
                raise ValueError("Invalid sparse roundoff correction.")
            if len(positions) and (positions.min() < 0 or positions.max() >= array.size or np.any(np.diff(positions) <= 0)):
                raise ValueError("Roundoff indices must be unique, increasing, and within the image.")
            if not np.isfinite(values).all() or np.any(np.abs(values) > 1e-7):
                raise ValueError("Roundoff correction exceeds FP32 tolerance.")

            locations = torch.from_numpy(positions.copy()).to(clean.device)
            correction = torch.from_numpy(values.copy()).to(clean.device)

    if not torch.isfinite(delta).all() or delta.abs().max() > record['epsilon'] + 1e-7:
        raise ValueError("Replay perturbation violates the RGB budget.")

    images = clean.clone()
    selected = clean[0, indices] + delta
    if locations is not None:
        flattened = selected.flatten()
        flattened[locations] += correction
        selected = flattened.reshape(selected.shape)

    images[0, indices] = selected
    if (images - clean).abs().max() > record['epsilon'] + 1e-7:
        raise ValueError("Corrected replay violates the RGB budget.")
    if not torch.isfinite(images).all() or images.min() < -1e-7 or images.max() > 1 + 1e-7:
        raise ValueError("Reconstructed RGB falls outside [0, 1].")

    return {**sample, 'images': images.clamp(0, 1)}


class AdversarialReplayDataset(Dataset):
    """
    Replay a complete corpus in its recorded chronological sample order.

    Parameters
    ----------
    dataset : NuScenesDataset
        Clean dataset configured for current-frame resized RGB before normalization.
    root : str or Path
        Completed corpus with a manifest and hashed records file.
    checkpoint_sha256 : str
        Expected frozen detector digest, checked before any sample is exposed.
    arm : str
        `pgd` or `random_noise`. Temporal commitment follows the manifest protocol
        in the evaluator; this dataset only reconstructs observations.
    """

    def __init__(self, dataset: NuScenesDataset, root: Union[str, Path], checkpoint_sha256: str, arm: str = 'pgd') -> None:
        self.dataset, self.root, self.arm = dataset, Path(root), arm
        self.manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['status'] != 'complete' or self.manifest['checkpoint_sha256'] != checkpoint_sha256:
            raise ValueError("Replay requires a complete corpus with the expected checkpoint.")
        if artifact_sha256(self.root / 'records.jsonl') != self.manifest['records_sha256']:
            raise ValueError("Replay record manifest hash mismatch.")

        self.records = [json.loads(line) for line in (self.root / 'records.jsonl').read_text(encoding='utf-8').splitlines()]
        tokens = [record['sample_token'] for record in self.records]
        if tokens != self.manifest['sample_tokens'] or len(tokens) != len(set(tokens)):
            raise ValueError("Replay records must exactly match the unique scheduled samples.")

        lookup = {token: index for index, token in enumerate(dataset.sample_tokens)}
        self.indices = [lookup[token] for token in tokens]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> NuScenesSample:
        sample = self.dataset[self.indices[index]]
        return replay_adversarial_observation(self.root, sample, self.records[index], self.arm)
