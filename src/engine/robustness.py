import csv
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import torch

from .adversarial import load_adversarial_experiment
from .evaluator import load_bevformer_inference
from .temporal import TemporalBEVState
from ..configs import RobustnessEvaluationConfig
from ..utils import NuScenesDetectionMetrics
from ..utils.data import bevformer_collate_fn, move_batch_to_device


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
    inference = load_bevformer_inference(
        source['checkpoint_path'],
        device=config.device,
        dataroot=config.dataroot,
        expected_sha256=source['checkpoint_sha256']
    )
    dataset = inference.dataset
    if dataset.sample_tokens != source['contract']['val_dataset']['sample_tokens']:
        raise ValueError("Installed validation sample order differs from the frozen checkpoint.")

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
