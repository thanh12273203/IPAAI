import csv
import hashlib
import json
import os
import platform
import random
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from nuscenes.utils.splits import create_splits_scenes

import torch

from .evaluator import BEVFormerInference, load_bevformer_inference
from .temporal import TemporalBEVState
from ..configs import DataConfig, ModelConfig, RobustnessEvaluationConfig
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    SceneSplitManifest,
    bevformer_collate_fn,
    experiment_scene_manifest,
    load_experiment_partition,
    move_batch_to_device,
    validate_experiment_partition
)


def _json_bytes(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _checkpoint_source(checkpoint_path: Path, partition: Optional[Dict] = None) -> Dict[str, Any]:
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
    for name in ('train_dataset', 'val_dataset'):
        if 'dataset' in contract[name] or 'indices' in contract[name]:
            raise ValueError("The frozen baseline requires complete datasets, not subset identities.")

    manifest = SceneSplitManifest.from_dict(contract['val_dataset']['manifest'])
    if contract['train_dataset']['manifest'] != contract['val_dataset']['manifest']:
        raise ValueError("Saved training and validation manifests must agree.")

    official = create_splits_scenes()
    if partition is not None:
        expected = experiment_scene_manifest(partition)
        if manifest != expected:
            raise ValueError("Checkpoint must use exactly the frozen 700-train/50-development manifest.")

        for dataset, split in (('train_dataset', 'train'), ('val_dataset', 'development')):
            tokens = contract[dataset].get('sample_tokens')
            if (
                not isinstance(tokens, list)
                or len(tokens) != partition['keyframe_counts'][split]
                or hashlib.sha256(json.dumps(tokens).encode('utf-8')).hexdigest() != partition['sample_order_sha256'][split]
            ):
                raise ValueError("Checkpoint sample population/order differs from the pretraining partition.")

    elif (
        manifest.dataset_version != 'v1.0-trainval'
        or {scene.name for scene in manifest.train_scenes} != set(official['train'])
        or {scene.name for scene in manifest.validation_scenes} != set(official['val'])
    ):
        raise ValueError("The baseline must use all 700 official training and 150 validation scenes.")

    return {
        'schema_version': 1 if partition is None else 2,
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_sha256': digest,
        'checkpoint_bytes': before.st_size,
        'checkpoint_format': checkpoint['format'],
        'epoch': checkpoint['epoch'],
        'optimizer_step': checkpoint['optimizer_step'],
        'run_name': checkpoint['run_name'],
        'contract_sha256': hashlib.sha256(_json_bytes(contract)).hexdigest(),
        'contract': contract,
        **({} if partition is None else {'experiment_partition': partition})
    }


def _scene_partition(source: Dict[str, Any], seed: int, smoke_scene_count: int) -> Dict[str, Any]:
    if source.get('schema_version') == 2:
        partition = source['experiment_partition']
        validate_experiment_partition(partition)
        if seed != partition['seed'] or smoke_scene_count != partition['smoke_scene_count']:
            raise ValueError("Use the pretraining partition seed and smoke count; do not repartition after training.")

        return partition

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
    smoke_scene_count: int = 2,
    partition_path: Optional[Union[str, Path]] = None
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Pin a completed detector to its independent or historical scene partition.

    Parameters
    ----------
    checkpoint_path : str or Path
        Explicit epoch-16 full checkpoint; never resolved through latest-file lookup.
    manifest_path : str or Path
        Scene partition destination; reuse the independent partition for fresh runs.
    source_path : str or Path
        Immutable checkpoint contract snapshot under `logs/adversarial`.
    seed : int
        Must match an independent partition; otherwise selects historical 30/120 scenes.
    smoke_scene_count : int
        Number of complete development scenes selected for smoke tests.
    partition_path : str or Path, optional
        Independent 700/50/100 partition frozen before training. Required for
        the new 700/50 checkpoint; omission retains historical 700/150 behavior.
        May equal `manifest_path`; existing contents remain immutable.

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

    partition = None if partition_path is None else load_experiment_partition(partition_path)
    source = _checkpoint_source(checkpoint_path, partition)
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
    if source.get('schema_version') not in (1, 2):
        raise ValueError("Unsupported frozen source schema.")

    partition = source.get('experiment_partition') if source['schema_version'] == 2 else None
    actual = _checkpoint_source(Path(source['checkpoint_path']), partition)
    if actual != source:
        raise ValueError("Frozen checkpoint provenance or saved contract does not match.")
    if manifest != _scene_partition(actual, manifest['seed'], manifest['smoke_scene_count']):
        raise ValueError("Frozen scene partition does not match the checkpoint and recorded selection policy.")

    return source, manifest


def _load_frozen_inference(source: Dict[str, Any], config: RobustnessEvaluationConfig) -> BEVFormerInference:
    options = {}
    if source.get('schema_version') == 2:
        partition = load_experiment_partition(
            config.manifest_path,
            dataroot=config.dataroot or source['contract']['data']['dataroot']
        )
        if partition != source['experiment_partition']:
            raise ValueError("Inference partition differs from the frozen detector binding.")

        options['evaluation_manifest'] = experiment_scene_manifest(partition, config.subset)

    inference = load_bevformer_inference(
        source['checkpoint_path'],
        device=config.device,
        dataroot=config.dataroot,
        expected_sha256=source['checkpoint_sha256'],
        **options
    )
    if (
        source.get('schema_version') != 2
        and inference.dataset.sample_tokens != source['contract']['val_dataset']['sample_tokens']
    ):
        raise ValueError("Installed sample order differs from the frozen detector dataset.")

    return inference


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def evaluate_clean_reference(config: RobustnessEvaluationConfig, run_name: str) -> Path:
    """
    Evaluate complete frozen scenes and persist clean predictions and metrics.

    Parameters
    ----------
    config : RobustnessEvaluationConfig
        Source/partition paths, selected subset, device, and artifact roots.
    run_name : str
        New single-component directory name shared by logs and outputs.

    Returns
    -------
    Path
        Completed metrics JSON. Predictions use current-ego metric boxes and
        include paired prepared targets, not official global-frame submissions.

    Notes
    -----
    Runs FP32 chronological inference with fresh state, no undocumented warmup,
    and saved decoding thresholds. Metrics pool all selected frames. This uses
    the same prepared-box diagnostic evaluator as training; NDS remains absent.
    Existing runs are never overwritten. Failed runs retain an explicit status;
    only a metrics file with `status='complete'` denotes a completed reference.
    """
    if not isinstance(run_name, str) or not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("`run_name` must be a nonempty directory name.")

    output = Path(config.output_dir) / run_name
    logs = Path(config.logging_dir) / run_name
    if output.resolve() == logs.resolve():
        raise ValueError("Log and result directories must be distinct.")
    if output.exists() or logs.exists():
        raise FileExistsError("Evaluation run already exists; use a new run name.")

    source, partition = load_adversarial_experiment(config.manifest_path, config.source_path)
    inference = _load_frozen_inference(source, config)
    dataset = inference.dataset

    references = partition[f'{config.subset}_scenes']
    selected = {scene['token'] for scene in references}
    indices = [index for index, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] in selected]
    tokens = [dataset.sample_tokens[index] for index in indices]
    found = {dataset.samples[token]['scene_token'] for token in tokens}
    if not tokens or found != selected:
        raise ValueError("Every selected scene must contain its complete keyframe chain.")

    device = torch.device(config.device)
    output.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=False)
    predictions_dir = output / 'predictions'
    predictions_dir.mkdir()
    _write_json(logs / 'source.json', source)
    _write_json(logs / 'config.json', {**asdict(config), 'run_name': run_name, 'resolved': inference.metadata, 'scenes': references})
    _write_json(logs / 'environment.json', {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
        'cpu_threads': torch.get_num_threads(),
        'precision': 'fp32',
        'matmul_precision': torch.get_float32_matmul_precision(),
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32
    })
    _write_json(logs / 'status.json', {'status': 'running', 'expected_samples': len(tokens)})
    metric = NuScenesDetectionMetrics()
    state = TemporalBEVState()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    completed = 0
    temporary = predictions_dir / 'clean.jsonl.tmp'
    try:
        with temporary.open('x', encoding='utf-8') as stream, torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            for index in indices:
                batch = bevformer_collate_fn([dataset[index]], config=inference.data_config)
                moved = move_batch_to_device(batch, device)
                prediction = inference.model.detection_head.decode(state.forward(inference.model, moved))[0]
                prediction = {name: value.detach().cpu() for name, value in prediction.items()}
                metric.update(batch['sample_tokens'], [prediction], batch['targets'])
                record = {
                    'sample_token': batch['sample_tokens'][0],
                    'scene_token': batch['scene_tokens'][0],
                    'timestamp': int(batch['timestamps'][0, -1]),
                    'coordinate_frame': 'current_ego',
                    'prediction': {name: value.tolist() for name, value in prediction.items()},
                    'target': {name: batch['targets'][0][name].tolist() for name in ('boxes', 'labels')}
                }
                stream.write(json.dumps(record, allow_nan=False) + '\n')
                completed += 1
                if completed == 1 or completed % 10 == 0 or completed == len(tokens):
                    print(f"Clean {config.subset}: {completed}/{len(tokens)} frames", flush=True)

        if device.type == 'cuda':
            torch.cuda.synchronize(device)

        metrics = metric.compute()
        report = {
            'status': 'complete',
            'arm': 'clean',
            'subset': config.subset,
            'checkpoint_sha256': source['checkpoint_sha256'],
            'contract_sha256': source['contract_sha256'],
            'scene_partition': partition,
            'sample_tokens': tokens,
            'temporal_protocol': 'chronological',
            'warmup_frames': 0,
            'precision': 'fp32',
            'decoding': inference.metadata['model'],
            'metrics': metrics,
            'runtime_seconds': time.perf_counter() - start,
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
            'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20 if device.type == 'cuda' else None,
            'prediction_format': 'prepared_current_ego_boxes_v1',
            'metric_scope': "Local prepared-box diagnostics; not full official nuScenes scoring. NDS, mAVE, and mAAE unavailable."
        }
        with (output / 'per_class.csv').open('x', newline='', encoding='utf-8') as stream:
            fields = ['class', 'AP', 'mATE', 'mASE', 'mAOE', 'mAVE', 'mAAE']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for name, values in metrics['per_class'].items():
                writer.writerow({'class': name, **{key: values[key] for key in fields[1:]}})

        temporary.rename(predictions_dir / 'clean.jsonl')
        _write_json(output / 'metrics.json', report)
        _write_json(logs / 'status.json', {'status': 'complete', 'completed_samples': completed})
    except BaseException as error:
        _write_json(logs / 'status.json', {'status': 'failed', 'completed_samples': completed, 'error': str(error)})
        raise

    return output / 'metrics.json'
