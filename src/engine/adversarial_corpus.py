import csv
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

import torch
from torch import Tensor

from .adversarial import _load_frozen_inference, _write_frozen_json, load_adversarial_experiment
from .evaluator import BEVFormerInference
from .temporal import TemporalBEVCandidate, TemporalBEVState
from ..attacks import (
    FinalClassificationObjective,
    FixedLocalizationObjective,
    bounded_random_noise,
    evaluate_localization_targets,
    projected_gradient_ascent,
    summarize_localization
)
from ..configs import LossConfig, PGDConfig, PGDCorpusConfig, PGDDiagnosticConfig, PGDSweepConfig
from ..contracts import BEVBatch
from ..models import BEVFormer
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    CAMERA_CHANNELS,
    AdversarialReplayDataset,
    ImagePreprocessor,
    artifact_sha256,
    bevformer_collate_fn,
    move_batch_to_device,
    replay_adversarial_observation,
    save_adversarial_observation
)


def _json_payload(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _normalized_config(value: Any) -> Any:
    if isinstance(value, list):
        return [_normalized_config(item) for item in value]
    if not isinstance(value, dict):
        return value

    return {
        key: json.loads(_json_payload(asdict(PGDConfig(**item)))) if key == 'attack' else _normalized_config(item)
        for key, item in value.items()
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(_json_payload(value) + '\n', encoding='utf-8')
    temporary.replace(path)


def _prediction_tensors(value: Dict[str, Any]) -> Dict[str, Tensor]:
    result = {
        'boxes': torch.tensor(value['boxes'], dtype=torch.float32).reshape(-1, 7),
        'labels': torch.tensor(value['labels'], dtype=torch.int64)
    }
    if 'query_indices' in value:
        result['query_indices'] = torch.tensor(value['query_indices'], dtype=torch.int64)
    if 'scores' in value:
        result['scores'] = torch.tensor(value['scores'], dtype=torch.float32)

    return result


def _candidate(
    model: BEVFormer,
    state: TemporalBEVState,
    batch: BEVBatch,
    rgb: Tensor,
    transform: ImagePreprocessor,
    decoder_gradient_policy: str = 'detached'
) -> TemporalBEVCandidate:
    return state.candidate(
        model,
        {**batch, 'images': transform.normalize(rgb).unsqueeze(1)},
        detach_decoder_references=decoder_gradient_policy == 'detached'
    )


def _commit_observation(
    model: BEVFormer,
    state: TemporalBEVState,
    proposed: TemporalBEVCandidate,
    batch: BEVBatch,
    clean_rgb: Tensor,
    transform: ImagePreprocessor,
    protocol: str,
    arm: str
) -> None:
    if protocol == 'isolated' and arm != 'clean':
        proposed = _candidate(model, state, batch, clean_rgb, transform)

    state.commit(proposed)


def _setup(config: Union[PGDCorpusConfig, PGDSweepConfig]) -> Tuple[Dict[str, Any], Dict[str, Any], BEVFormerInference, ImagePreprocessor]:
    source, partition = load_adversarial_experiment(config.evaluation.manifest_path, config.evaluation.source_path)
    inference = _load_frozen_inference(source, config.evaluation)

    transform = ImagePreprocessor(inference.data_config.image_size, mean=inference.data_config.mean, std=inference.data_config.std)
    inference.dataset.image_transform = transform.resize_rgb
    return source, partition, inference, transform


def generate_adversarial_corpus(config: PGDCorpusConfig, run_name: str, resume: bool = False) -> Path:
    """
    Generate complete scenes with isolated, burst, or continuous temporal PGD.

    Parameters
    ----------
    config : PGDCorpusConfig
        Frozen subset, attack budget, explicit intervals, and artifact roots.
    run_name : str
        Single directory name shared by logs, outputs, and perturbations.
    resume : bool
        Verify and reuse completed scenes. Interrupted scenes restart from frame
        zero with sample-derived seeds; conflicting configurations are rejected.

    Returns
    -------
    Path
        Paired clean/noise/PGD metrics pooled across the exact scheduled samples.

    Notes
    -----
    One Linux worker owns the corpus lock. Scene completion is published only
    after every record and delta is written. All frames, including warmup,
    recovery, empty targets, and ineffective attacks, stay in the evaluation.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("`run_name` must be one directory name.")

    root = Path(config.artifact_dir) / run_name
    output = Path(config.evaluation.output_dir) / run_name
    logs = Path(config.evaluation.logging_dir) / run_name
    if len({path.resolve() for path in (root, output, logs)}) != 3:
        raise ValueError("Data, logs, and outputs must have distinct run directories.")
    if not resume and any(path.exists() for path in (root, output, logs)):
        raise FileExistsError("Run exists; use explicit resume or a new run name.")
    if resume and not (root / 'manifest.json').is_file():
        raise ValueError("Resume requires an existing corpus manifest.")

    if os.name != 'posix':
        raise RuntimeError("Corpus generation currently requires POSIX file locking.")

    import fcntl

    source, partition, inference, transform = _setup(config)
    references = partition[f'{config.evaluation.subset}_scenes']
    dataset, model = inference.dataset, inference.model
    scenes = {
        scene['token']: [i for i, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] == scene['token']]
        for scene in references
    }
    if any(not indices for indices in scenes.values()):
        raise ValueError("Each scheduled scene must contain a complete keyframe chain.")
    if config.protocol == 'burst' and any(config.burst_start + config.burst_length >= len(indices) for indices in scenes.values()):
        raise ValueError("Burst schedule must leave at least one clean recovery frame in every scene.")

    tokens = [dataset.sample_tokens[index] for indices in scenes.values() for index in indices]
    provenance = {
        'schema_version': 1,
        'checkpoint_sha256': source['checkpoint_sha256'],
        'contract_sha256': source['contract_sha256'],
        'config': asdict(config),
        'sample_tokens': tokens,
        'scenes': references,
        'preprocessing': {'data': asdict(inference.data_config), 'resize': 'bilinear_antialias_align_corners_false'},
        'environment': {
            'torch': str(torch.__version__),
            'cuda': torch.version.cuda,
            'device': config.evaluation.device,
            'precision': 'fp32',
            'cpu_threads': torch.get_num_threads(),
            'matmul_precision': torch.get_float32_matmul_precision(),
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32
        }
    }
    provenance = json.loads(_json_payload(provenance))
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and (root / 'manifest.json').exists():
            raise FileExistsError("Corpus was created by another worker; use explicit resume.")

        if resume:
            prior = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
            if _normalized_config(prior['provenance']) != _normalized_config(provenance):
                raise ValueError("Resume configuration, checkpoint, environment, or sample schedule changed.")

        manifest = {
            'status': 'running',
            'checkpoint_sha256': source['checkpoint_sha256'],
            'sample_tokens': tokens,
            'provenance': provenance
        }
        _write_json(root / 'manifest.json', manifest)
        _write_json(logs / 'source.json', source)
        _write_json(logs / 'config.json', asdict(config))
        _write_json(logs / 'environment.json', provenance['environment'])
        _write_json(logs / 'status.json', {'status': 'running'})
        output.mkdir(parents=True, exist_ok=True)
        try:
            records = _generate_scenes(config, root, logs, scenes, inference, transform, source, resume)
            temporary = root / 'records.jsonl.tmp'
            temporary.write_text(''.join(_json_payload(record) + '\n' for record in records), encoding='utf-8')
            temporary.replace(root / 'records.jsonl')
            report = _summarize(records, provenance)
            _write_json(output / 'metrics.json', report)
            with (output / 'per_class.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=['arm', 'class', 'AP', 'mATE', 'mASE', 'mAOE'])
                writer.writeheader()
                for arm, metrics in report['arms'].items():
                    for name, values in metrics['per_class'].items():
                        writer.writerow({'arm': arm, 'class': name, **{key: values[key] for key in ('AP', 'mATE', 'mASE', 'mAOE')}})

            manifest.update(status='complete', records_sha256=artifact_sha256(root / 'records.jsonl'))
            _write_json(root / 'manifest.json', manifest)
            _write_json(logs / 'status.json', {'status': 'complete', 'num_samples': len(records)})
        except BaseException as error:
            _write_json(logs / 'status.json', {'status': 'failed', 'error': str(error)})
            raise

    return output / 'metrics.json'


def _generate_scenes(
    config: PGDCorpusConfig,
    root: Path,
    logs: Path,
    scenes: Dict[str, List[int]],
    inference: BEVFormerInference,
    transform: ImagePreprocessor,
    source: Dict[str, Any],
    resume: bool
) -> List[Dict[str, Any]]:
    model, dataset = inference.model, inference.dataset
    criterion = FinalClassificationObjective(LossConfig(**source['contract']['loss']), inference.data_config.center_range).eval()
    device = torch.device(config.evaluation.device)
    all_records = []
    for scene, indices in scenes.items():
        if Path(scene).name != scene or scene in ('.', '..'):
            raise ValueError("Scene token must be a single path component.")

        completed = root / 'scenes' / f'{scene}.json'
        if resume and completed.exists():
            payload = json.loads(completed.read_text(encoding='utf-8'))
            records = payload['records']
            if hashlib.sha256(_json_payload(records).encode()).hexdigest() != payload['sha256']:
                raise ValueError("Completed scene record checksum changed.")
            if [record['sample_token'] for record in records] != [dataset.sample_tokens[index] for index in indices]:
                raise ValueError("Completed scene sample schedule changed.")

            for index, record in zip(indices, records):
                sample = dataset[index]
                for arm in ('pgd', 'random_noise'):
                    replay_adversarial_observation(root, sample, record, arm)

            all_records.extend(records)
            print(f"Verified completed scene {scene}: {len(records)} frames", flush=True)
            continue

        # This directory belongs solely to an uncommitted scene in this run.
        partial = root / 'perturbations' / scene
        if partial.exists():
            shutil.rmtree(partial)

        states = {arm: TemporalBEVState() for arm in ('clean', 'random_noise', 'pgd')}
        records = []
        for position, index in enumerate(indices):
            started = time.perf_counter()
            sample = dataset[index]
            batch = move_batch_to_device(bevformer_collate_fn([sample], inference.data_config), device)
            rgb = batch['images'][:, -1]
            seed = int.from_bytes(hashlib.sha256(f"{config.attack.seed}:{sample['sample_token']}".encode()).digest()[:8], 'big') % (2**63 - 1)
            attack = replace(config.attack, seed=seed)
            scheduled = config.attacks_frame(position)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            versions = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}

            frame_criterion = criterion
            if attack.objective != 'classification':
                with torch.no_grad():
                    clean_output = _candidate(model, states['clean'], batch, rgb, transform).output
                    frame_criterion = FixedLocalizationObjective(
                        clean_decoded=model.detection_head.decode(clean_output)[0],
                        targets=batch['targets'][0],
                        center_range=inference.data_config.center_range,
                        objective=attack.objective,
                        match_distance=attack.localization_match_distance
                    )

            def objective(value: Tensor) -> Tensor:
                proposed = _candidate(
                    model,
                    states['pgd'],
                    batch,
                    value,
                    transform,
                    decoder_gradient_policy=attack.decoder_gradient_policy
                )
                return frame_criterion(proposed.output, batch['targets'])

            if scheduled:
                no_eligible = isinstance(frame_criterion, FixedLocalizationObjective) and not frame_criterion.associations
                result = projected_gradient_ascent(
                    rgb=rgb,
                    objective=objective,
                    config=replace(attack, epsilon=0.) if no_eligible else attack,
                    empty_targets=len(batch['targets'][0]['labels']) == 0
                )
                if no_eligible:
                    result = replace(result, status='no_eligible_targets')

                observations = {'pgd': result.rgb, 'random_noise': bounded_random_noise(rgb, attack)}
                diagnostics = {
                    'attack_status': result.status,
                    'unperturbed_current_objective': result.clean_objective,
                    'best_objective': result.best_objective,
                    'selected_restart': result.restart,
                    'selected_iteration': result.iteration,
                    'linf': result.linf,
                    'trace': result.trace
                }
            else:
                observations = {'pgd': rgb, 'random_noise': rgb}
                diagnostics = {'attack_status': 'not_scheduled', 'linf': 0., 'trace': []}

            record = save_adversarial_observation(
                root,
                sample,
                observations,
                list(attack.cameras),
                attack.epsilon,
                {
                    **diagnostics,
                    'frame_index': position,
                    'scheduled': scheduled,
                    'empty_targets': len(batch['targets'][0]['labels']) == 0,
                    'seed': seed,
                    'protocol': config.protocol
                }
            )
            replayed = {}
            for arm in ('pgd', 'random_noise'):
                replayed[arm] = replay_adversarial_observation(root, sample, record, arm)['images'].to(device)
                torch.testing.assert_close(replayed[arm], observations[arm], rtol=0, atol=0)

            if isinstance(frame_criterion, FixedLocalizationObjective):
                record['localization'] = {
                    'objective': attack.objective,
                    'match_distance': attack.localization_match_distance,
                    'associations': frame_criterion.associations
                }

            record['predictions'] = {}
            record['targets'] = {key: batch['targets'][0][key].cpu().tolist() for key in ('boxes', 'labels')}
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                original = _candidate(model, states['pgd'], batch, observations['pgd'], transform).output
                for arm, value in (('clean', rgb), ('random_noise', replayed['random_noise']), ('pgd', replayed['pgd'])):
                    proposed = _candidate(model, states[arm], batch, value, transform)
                    if arm == 'pgd':
                        for key in ('class_logits', 'box_predictions'):
                            torch.testing.assert_close(proposed.output[key], original[key], rtol=1e-5, atol=1e-6)

                    decoded = model.detection_head.decode(proposed.output)[0]
                    record['predictions'][arm] = {key: value.cpu().tolist() for key, value in decoded.items()}
                    _commit_observation(model, states[arm], proposed, batch, rgb, transform, config.protocol, arm)

            if versions != {
                name: value._version for name, value in model.state_dict(keep_vars=True).items()
            } or any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("Attack changed model state or populated parameter gradients.")
            if device.type == 'cuda':
                torch.cuda.synchronize(device)

            record['runtime_seconds'] = time.perf_counter() - started
            record['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None
            record['serialization_verified'] = True
            records.append(record)
            _write_json(
                logs / 'progress.json',
                {
                    'scene': scene,
                    'frame': position + 1,
                    'scene_frames': len(indices),
                    'completed_scenes': len({item['scene_token'] for item in all_records})
                }
            )
            print(f"{config.protocol} {sample['sample_token']}: {position + 1}/{len(indices)} ({record['runtime_seconds']:.1f}s)", flush=True)

        _write_json(completed, {'records': records, 'sha256': hashlib.sha256(_json_payload(records).encode()).hexdigest()})
        all_records.extend(records)

    return all_records


def _summarize(records: List[Dict[str, Any]], provenance: Dict[str, Any]) -> Dict[str, Any]:
    metrics = {arm: NuScenesDetectionMetrics() for arm in ('clean', 'random_noise', 'pgd')}
    for record in records:
        for arm, metric in metrics.items():
            metric.update(
                [record['sample_token']],
                [_prediction_tensors(record['predictions'][arm])],
                [_prediction_tensors(record['targets'])]
            )

    arms = {arm: metric.compute() for arm, metric in metrics.items()}
    localization = {}
    selected = [record for record in records if 'localization' in record]
    if selected:
        for arm in arms:
            localization[arm] = summarize_localization([
                evaluate_localization_targets(
                    _prediction_tensors(record['predictions'][arm]),
                    _prediction_tensors(record['targets']),
                    record['localization']['associations'],
                    record['localization']['match_distance']
                )
                for record in selected
            ])

    clean = arms['clean']['mAP']
    drop = clean - arms['pgd']['mAP']
    return {
        'status': 'complete',
        'provenance': provenance,
        'arms': arms,
        'localization': localization,
        'no_eligible_target_samples': sum(record['attack_status'] == 'no_eligible_targets' for record in records),
        'mAP_drop': drop,
        'relative_mAP_drop': drop / clean if clean > 0 else None,
        'num_samples': len(records),
        'scheduled_samples': sum(record['scheduled'] for record in records),
        'improved_samples': sum(record['attack_status'] == 'improved' for record in records),
        'empty_target_samples': sum(record['empty_targets'] for record in records),
        'max_linf': max(record['linf'] for record in records),
        'runtime_seconds': sum(record['runtime_seconds'] for record in records),
        'peak_allocated_mib': max((record['peak_allocated_mib'] or 0 for record in records), default=0),
        'metric_scope': "Paired prepared-box diagnostics, not official nuScenes scoring. NDS/mAVE/mAAE unavailable."
    }


def report_adversarial_phases(root: Path, destination: Path) -> Path:
    """
    Report paired metrics during attacks and subsequent clean recovery frames.

    Parameters
    ----------
    root : Path
        Completed corpus directory containing hashed prediction records.
    destination : Path
        Output JSON report. No model execution is required.

    Returns
    -------
    Path
        Report with whole-corpus and phase-specific metrics on identical samples
        for each arm. Recovery offsets count keyframes after the last attack.
    """
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError("Phase reporting requires a complete corpus.")
    if artifact_sha256(root / 'records.jsonl') != manifest['records_sha256']:
        raise ValueError("Corpus record hash mismatch.")

    records = [json.loads(line) for line in (root / 'records.jsonl').read_text(encoding='utf-8').splitlines()]
    tokens = [record['sample_token'] for record in records]
    if tokens != manifest['sample_tokens'] or len(tokens) != len(set(tokens)):
        raise ValueError("Phase records must match the unique corpus samples.")

    last_attack = {}
    groups = {
        'all': records,
        'warmup': [],
        'attack': [],
        'recovery_1': [],
        'recovery_2_3': [],
        'recovery_4_8': [],
        'recovery_9_plus': []
    }
    for record in records:
        scene = record['scene_token']
        if record['scheduled']:
            last_attack[scene] = record['frame_index']
            group = 'attack'
        elif scene not in last_attack:
            group = 'warmup'
        else:
            offset = record['frame_index'] - last_attack[scene]
            if offset == 1:
                group = 'recovery_1'
            elif offset <= 3:
                group = 'recovery_2_3'
            elif offset <= 8:
                group = 'recovery_4_8'
            else:
                group = 'recovery_9_plus'

        groups[group].append(record)

    phases = {}
    for name, selected in groups.items():
        if not selected:
            continue

        summary = _summarize(selected, manifest['provenance'])
        phases[name] = {key: summary[key] for key in ('num_samples', 'arms', 'mAP_drop', 'relative_mAP_drop')}
        phases[name]['sample_tokens'] = [record['sample_token'] for record in selected]

    report = {
        'provenance': manifest['provenance'],
        'records_sha256': manifest['records_sha256'],
        'phases': phases,
        'notes': (
            "Each phase pools its own matched sample set. "
            "Compare arms within a phase; phase mAP values are not directly comparable across different frames. "
            "Small recovery groups are descriptive diagnostics, not statistical evidence of recovery."
        )
    }
    _write_json(destination, report)
    return destination


def verify_adversarial_corpus(config: PGDCorpusConfig, run_name: str) -> Path:
    """
    Independently replay a completed corpus and verify predictions and metrics.

    Parameters
    ----------
    config : PGDCorpusConfig
        Same frozen configuration used for generation.
    run_name : str
        Completed corpus run directory name.

    Returns
    -------
    Path
        Verification report after chronological re-inference of all three arms.
    """
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError("`run_name` must be one directory name.")

    source, _, inference, transform = _setup(config)
    root = Path(config.artifact_dir) / run_name
    replay = AdversarialReplayDataset(inference.dataset, root, source['checkpoint_sha256'])
    if _normalized_config(replay.manifest['provenance']['config']) != _normalized_config(json.loads(_json_payload(asdict(config)))):
        raise ValueError("Replay configuration differs from generation.")

    states = {arm: TemporalBEVState() for arm in ('clean', 'random_noise', 'pgd')}
    device = torch.device(config.evaluation.device)
    replay_records = []
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        for position, record in enumerate(replay.records):
            clean = inference.dataset[replay.indices[position]]
            batch = move_batch_to_device(bevformer_collate_fn([clean], inference.data_config), device)
            rgb = batch['images'][:, -1]
            updated = {**record, 'predictions': {}}
            for arm in states:
                value = rgb if arm == 'clean' else replay_adversarial_observation(root, clean, record, arm)['images'].to(device)
                proposed = _candidate(inference.model, states[arm], batch, value, transform)
                decoded = inference.model.detection_head.decode(proposed.output)[0]
                saved = record['predictions'][arm]
                for key in ('boxes', 'labels', 'scores', 'query_indices'):
                    if key in decoded:
                        expected = torch.tensor(saved[key], dtype=decoded[key].dtype, device=device).reshape(decoded[key].shape)
                        torch.testing.assert_close(decoded[key], expected, rtol=1e-5, atol=1e-6)

                updated['predictions'][arm] = {key: value.cpu().tolist() for key, value in decoded.items()}
                _commit_observation(inference.model, states[arm], proposed, batch, rgb, transform, config.protocol, arm)

            replay_records.append(updated)
            if (position + 1) % 10 == 0:
                print(f"Verified replay: {position + 1}/{len(replay)} frames", flush=True)

    report = _summarize(replay_records, replay.manifest['provenance'])
    original = json.loads((Path(config.evaluation.output_dir) / run_name / 'metrics.json').read_text(encoding='utf-8'))
    if _json_payload(report['localization']) != _json_payload(original.get('localization', {})):
        raise ValueError("Replay localization metrics differ from generation metrics.")
    if _json_payload(report['arms']) != _json_payload(original['arms']):
        raise ValueError("Replay metrics differ from generation metrics.")

    destination = Path(config.evaluation.output_dir) / run_name / 'replay_verification.json'
    _write_json(destination, {'status': 'complete', 'num_samples': len(replay), 'predictions_verified': True, 'metrics_match_exactly': True})
    return destination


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

    inference = _load_frozen_inference(source, evaluation)
    model, dataset = inference.model, inference.dataset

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
        return _candidate(
            model,
            state,
            batch,
            value,
            preprocessor,
            decoder_gradient_policy=config.attack.decoder_gradient_policy
        )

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
