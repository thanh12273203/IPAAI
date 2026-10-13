import hashlib
import json
import os
import random
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
from nuscenes.utils.splits import create_splits_scenes

import torch
from torch import Tensor

from .evaluator import load_bevformer_inference
from .temporal import TemporalBEVCandidate, TemporalBEVState
from ..attacks import FinalClassificationObjective, FixedLocalizationObjective, bounded_random_noise, evaluate_localization_targets, projected_gradient_ascent
from ..configs import DataConfig, LossConfig, ModelConfig, PGDDiagnosticConfig
from ..utils import NuScenesDetectionMetrics
from ..utils.data import CAMERA_CHANNELS, ImagePreprocessor, SceneSplitManifest, bevformer_collate_fn, move_batch_to_device


def _json_bytes(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _checkpoint_source(checkpoint_path: Path) -> Dict[str, Any]:
    with checkpoint_path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=True)
        after = os.fstat(stream.fileno())

    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Checkpoint changed while reading; freeze a stable completed checkpoint.")
    if checkpoint.get('format') != 'bevformer_trainer_v1' or not checkpoint.get('model_state_dict'):
        raise ValueError("Use a full BEVFormer trainer checkpoint containing model weights and contract.")
    if checkpoint.get('epoch') != 16 or checkpoint.get('batch_offset') != 0:
        raise ValueError("The initial adversarial baseline requires the completed epoch-16 checkpoint.")

    # JSON normalization preserves the complete contract while converting tuples to lists.
    contract = json.loads(_json_bytes(checkpoint['contract']))
    ModelConfig(**contract['model']).validate_data_config(DataConfig(**contract['data']))
    manifest = SceneSplitManifest.from_dict(contract['val_dataset']['manifest'])
    if contract['train_dataset']['manifest'] != contract['val_dataset']['manifest']:
        raise ValueError("Saved training and validation manifests must agree.")

    official = create_splits_scenes()
    if (
        manifest.dataset_version != 'v1.0-trainval'
        or {scene.name for scene in manifest.train_scenes} != set(official['train'])
        or {scene.name for scene in manifest.validation_scenes} != set(official['val'])
    ):
        raise ValueError("The baseline must use all 700 official training and 150 validation scenes.")

    return {
        'schema_version': 1,
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_sha256': digest,
        'checkpoint_bytes': before.st_size,
        'checkpoint_format': checkpoint['format'],
        'epoch': checkpoint['epoch'],
        'optimizer_step': checkpoint['optimizer_step'],
        'run_name': checkpoint['run_name'],
        'contract_sha256': hashlib.sha256(_json_bytes(contract)).hexdigest(),
        'contract': contract
    }


def _scene_partition(source: Dict[str, Any], seed: int, smoke_scene_count: int) -> Dict[str, Any]:
    if type(seed) is not int or seed < 0:
        raise ValueError("`seed` must be a nonnegative integer.")
    if type(smoke_scene_count) is not int or not 1 <= smoke_scene_count <= 30:
        raise ValueError("`smoke_scene_count` must be an integer between 1 and 30.")

    saved = SceneSplitManifest.from_dict(source['contract']['val_dataset']['manifest'])
    references = sorted(saved.validation_scenes, key=lambda scene: (scene.name, scene.token))
    random.Random(seed).shuffle(references)
    development = references[:30]
    evaluation = references[30:]
    smoke = development[:smoke_scene_count]
    return {
        'schema_version': 1,
        'dataset_version': saved.dataset_version,
        'checkpoint_sha256': source['checkpoint_sha256'],
        'contract_sha256': source['contract_sha256'],
        'seed': seed,
        'partition_algorithm': 'sorted_scene_references_python_random_shuffle_v1',
        'smoke_scene_count': smoke_scene_count,
        'scene_execution': 'complete_scenes_chronological_keyframes',
        'evaluation_scope': "Held out from sanitizer development; previously monitored during detector training.",
        'development_scenes': [asdict(scene) for scene in sorted(development, key=lambda scene: scene.name)],
        'evaluation_scenes': [asdict(scene) for scene in sorted(evaluation, key=lambda scene: scene.name)],
        'smoke_scenes': [asdict(scene) for scene in sorted(smoke, key=lambda scene: scene.name)]
    }


def _check_existing(path: Path, payload: Dict[str, Any]) -> None:
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != payload:
        raise FileExistsError(f"Frozen experiment differs from existing artifact: {path}")


def _write_frozen_json(path: Path, payload: Dict[str, Any]) -> None:
    _check_existing(path, payload)
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_json_bytes(payload))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    try:
        # Publish a complete file without replacing a concurrent writer's artifact.
        try:
            os.link(temporary, path)
        except FileExistsError:
            _check_existing(path, payload)
    finally:
        temporary.unlink(missing_ok=True)


def freeze_adversarial_experiment(
    checkpoint_path: Union[str, Path],
    manifest_path: Union[str, Path],
    source_path: Union[str, Path],
    *,
    seed: int = 42,
    smoke_scene_count: int = 2
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Pin the completed detector and partition its official validation scenes.

    Parameters
    ----------
    checkpoint_path : str or Path
        Explicit epoch-16 full checkpoint; never resolved through latest-file lookup.
    manifest_path : str or Path
        Shared scene partition destination, normally `configs/adversarial/scenes.json`.
    source_path : str or Path
        Immutable checkpoint contract snapshot under `logs/adversarial`.
    seed : int
        Local random seed for selecting 30 development and 120 evaluation scenes.
    smoke_scene_count : int
        Number of complete development scenes selected for smoke tests.

    Returns
    -------
    Tuple[Dict[str, Any], Dict[str, Any]]
        Checkpoint provenance and scene partition, also persisted as JSON.

    Notes
    -----
    Relative paths are interpreted from the repository root working directory.
    Existing identical artifacts are reused; conflicting artifacts are rejected.
    Each file is published atomically. If interrupted between files, rerunning
    completes the pair. No detector execution or dataset modification occurs.
    """
    checkpoint_path, manifest_path, source_path = map(Path, (checkpoint_path, manifest_path, source_path))
    if len({path.resolve() for path in (checkpoint_path, manifest_path, source_path)}) != 3:
        raise ValueError("Checkpoint, manifest, and source paths must be distinct.")

    source = _checkpoint_source(checkpoint_path)
    manifest = _scene_partition(source, seed, smoke_scene_count)
    _check_existing(source_path, source)
    _check_existing(manifest_path, manifest)
    _write_frozen_json(source_path, source)
    _write_frozen_json(manifest_path, manifest)
    return source, manifest


def load_adversarial_experiment(
    manifest_path: Union[str, Path],
    source_path: Union[str, Path]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Verify a frozen experiment against its checkpoint before using its scenes.

    Parameters
    ----------
    manifest_path : str or Path
        Persisted development/evaluation/smoke partition.
    source_path : str or Path
        Persisted checkpoint path, SHA256, and complete saved contract.

    Returns
    -------
    Tuple[Dict[str, Any], Dict[str, Any]]
        Verified checkpoint provenance and deterministic scene partition.

    Notes
    -----
    Call from the repository root when stored paths are relative. Missing files,
    changed checkpoint bytes or contracts, and altered scene partitions fail
    rather than silently defining a different experiment. This loads on CPU
    without constructing a model, restoring an optimizer, or downloading weights.
    """
    source = json.loads(Path(source_path).read_text(encoding='utf-8'))
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    actual = _checkpoint_source(Path(source['checkpoint_path']))
    if actual != source:
        raise ValueError("Frozen checkpoint provenance or saved contract does not match.")
    if manifest != _scene_partition(actual, manifest['seed'], manifest['smoke_scene_count']):
        raise ValueError("Frozen scene partition does not match the checkpoint and recorded selection policy.")

    return source, manifest


def run_pgd_diagnostic(config: PGDDiagnosticConfig, run_name: str) -> Path:
    """
    Compare clean, uniform noise, and PGD on one fixed development frame.

    Parameters
    ----------
    config : PGDDiagnosticConfig
        Frozen source, selected frame, explicit clean warmup, and PGD settings.
    run_name : str
        New run name used under logs, outputs, and canonical attack data.

    Returns
    -------
    Path
        Diagnostic report with paired one-frame metrics, objective trace,
        achieved budget, perturbation provenance, runtime, and GPU memory.

    Notes
    -----
    This is an isolated-frame diagnostic, not a full corpus generator. No trial
    commits temporal state. Failures retain a failed status and must be rerun
    under a new name. Only the selected perturbation is saved as FP32 deltas.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("`run_name` must be a single directory name.")

    evaluation = config.evaluation
    output = Path(evaluation.output_dir) / run_name
    logs = Path(evaluation.logging_dir) / run_name
    artifacts = Path(config.artifact_dir) / run_name
    if len({path.resolve() for path in (output, logs, artifacts)}) != 3:
        raise ValueError("Output, log, and perturbation directories must be distinct.")
    if any(path.exists() for path in (output, logs, artifacts)):
        raise FileExistsError("Diagnostic run already exists; use a new name.")

    source, partition = load_adversarial_experiment(evaluation.manifest_path, evaluation.source_path)
    selected = next((scene for scene in partition['development_scenes'] if scene['name'] == config.scene), None)
    if selected is None:
        raise ValueError("Attack diagnostics must select a frozen development scene.")

    inference = load_bevformer_inference(
        source['checkpoint_path'],
        device=evaluation.device,
        dataroot=evaluation.dataroot,
        expected_sha256=source['checkpoint_sha256']
    )
    model, dataset = inference.model, inference.dataset
    if dataset.sample_tokens != source['contract']['val_dataset']['sample_tokens']:
        raise ValueError("Installed validation sample identities/order differ from the checkpoint.")

    indices = [index for index, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] == selected['token']]
    if config.frame_index >= len(indices):
        raise ValueError("Selected frame is outside the complete development scene.")

    preprocessor = ImagePreprocessor(inference.data_config.image_size, mean=inference.data_config.mean, std=inference.data_config.std)
    dataset.image_transform = preprocessor.resize_rgb
    device = torch.device(evaluation.device)
    state = TemporalBEVState()
    warmup_tokens, source_images = [], []
    for index in indices[:config.frame_index + 1]:
        sample = dataset[index]
        for path, token in zip(sample['camera_paths'][-1], sample['camera_sample_data_tokens'][-1]):
            with Path(path).open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()

            source_images.append({'sample_token': sample['sample_token'], 'camera_token': token, 'path': path, 'sha256': digest})

        batch = move_batch_to_device(bevformer_collate_fn([sample], inference.data_config), device)
        if index != indices[config.frame_index]:
            state.forward(model, {**batch, 'images': preprocessor.normalize(batch['images'])})
            warmup_tokens.append(sample['sample_token'])

    rgb = batch['images'][:, -1].detach()
    criterion = FinalClassificationObjective(LossConfig(**source['contract']['loss']), inference.data_config.center_range).eval()

    def candidate(value: Tensor) -> TemporalBEVCandidate:
        return state.candidate(model, {**batch, 'images': preprocessor.normalize(value).unsqueeze(1)})

    if config.attack.objective != 'classification':
        with torch.no_grad():
            criterion = FixedLocalizationObjective(
                clean_decoded=model.detection_head.decode(candidate(rgb).output)[0],
                targets=batch['targets'][0],
                center_range=inference.data_config.center_range,
                objective=config.attack.objective,
                match_distance=config.attack.localization_match_distance
            )

    def objective(value: Tensor) -> Tensor:
        return criterion(candidate(value).output, batch['targets'])

    for path in (output, logs, artifacts):
        path.mkdir(parents=True, exist_ok=False)

    _write_frozen_json(logs / 'config.json', asdict(config))
    _write_frozen_json(logs / 'source.json', source)
    _write_frozen_json(logs / 'environment.json', {
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'device': str(device),
        'precision': 'fp32',
        'cpu_threads': torch.get_num_threads(),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'
    })
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    before = {name: tensor._version for name, tensor in model.state_dict(keep_vars=True).items()}
    try:
        no_eligible = isinstance(criterion, FixedLocalizationObjective) and not criterion.associations
        result = projected_gradient_ascent(
            rgb=rgb,
            objective=objective,
            config=replace(config.attack, epsilon=0.) if no_eligible else config.attack,
            empty_targets=len(batch['targets'][0]['labels']) == 0
        )
        if no_eligible:
            result = replace(result, status='no_eligible_targets')

        noise = bounded_random_noise(rgb, config.attack)
        selected_cameras = [CAMERA_CHANNELS.index(name) for name in config.attack.cameras]
        delta = (result.rgb - rgb)[:, selected_cameras].cpu().numpy()
        delta_path = artifacts / 'perturbations' / selected['token'] / f"{sample['sample_token']}.npz"
        delta_path.parent.mkdir(parents=True)
        temporary = delta_path.with_suffix('.npz.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, delta=delta)

        temporary.rename(delta_path)
        with np.load(delta_path, allow_pickle=False) as saved:
            replay = rgb.clone()
            replay[:, selected_cameras] += torch.from_numpy(saved['delta']).to(device)

        torch.testing.assert_close(replay, result.rgb, rtol=0, atol=1e-7)
        arms = {}
        predictions = {}
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            original_output = candidate(result.rgb).output
            replay_output = candidate(replay).output
            for key in ('class_logits', 'box_predictions'):
                torch.testing.assert_close(original_output[key], replay_output[key], rtol=1e-5, atol=1e-6)

            for name, value in (('clean', rgb), ('random_noise', noise), ('pgd', replay)):
                proposed = candidate(value)
                decoded = model.detection_head.decode(proposed.output)
                metric = NuScenesDetectionMetrics()
                metric.update(batch['sample_tokens'], decoded, batch['targets'])
                arms[name] = {
                    'objective': float(criterion(proposed.output, batch['targets'])),
                    'metrics': metric.compute(),
                    'prediction_count': len(decoded[0]['boxes']),
                    'linf': float((value - rgb).abs().max())
                }
                if isinstance(criterion, FixedLocalizationObjective):
                    arms[name]['localization'] = evaluate_localization_targets(
                        predictions=decoded[0],
                        targets=batch['targets'][0],
                        associations=criterion.associations,
                        match_distance=config.attack.localization_match_distance
                    )

                predictions[name] = {key: value.cpu().tolist() for key, value in decoded[0].items()}

        if before != {name: tensor._version for name, tensor in model.state_dict(keep_vars=True).items()}:
            raise RuntimeError("Model parameters or buffers changed during the diagnostic.")
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("The attack populated model parameter gradients.")
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

        record = {
            'status': 'complete',
            'attack_status': result.status,
            'empty_targets': result.empty_targets,
            'checkpoint_sha256': source['checkpoint_sha256'],
            'contract_sha256': source['contract_sha256'],
            'sample_token': sample['sample_token'],
            'scene': selected,
            'frame_index': config.frame_index,
            'warmup_tokens': warmup_tokens,
            'temporal_protocol': 'isolated_frame_clean_history',
            'objective': 'weighted_final_decoder_sigmoid_focal' if config.attack.objective == 'classification' else config.attack.objective,
            'attack': asdict(config.attack),
            'selected_restart': result.restart,
            'selected_iteration': result.iteration,
            'clean_objective': result.clean_objective,
            'best_objective': result.best_objective,
            'linf': result.linf,
            'trace': result.trace,
            'arms': arms,
            'source_images': source_images,
            'preprocessing': asdict(inference.data_config),
            'delta_path': str(delta_path),
            'delta_camera_order': list(config.attack.cameras),
            'serialization_verified': True,
            'model_tensor_versions_unchanged': True,
            'runtime_seconds': time.perf_counter() - started,
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
            'metric_scope': "One-frame prepared-box diagnostics; not the 81-frame smoke mAP or official nuScenes scoring."
        }
        _write_frozen_json(artifacts / 'manifest.json', record)
        _write_frozen_json(output / 'metrics.json', record)
        _write_frozen_json(output / 'predictions.json', {
            'sample_token': sample['sample_token'],
            'coordinate_frame': 'current_ego',
            'predictions': predictions,
            'targets': {key: batch['targets'][0][key].cpu().tolist() for key in ('boxes', 'labels')}
        })
        _write_frozen_json(logs / 'status.json', {'status': 'complete'})
    except BaseException as error:
        _write_frozen_json(logs / 'status.json', {'status': 'failed', 'error': str(error)})
        raise

    return output / 'metrics.json'
