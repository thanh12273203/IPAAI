import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .bevformer_trainer import BEVFormerTrainer, _restore_rng, _rng_state
from .temporal import temporal_detection_forward
from ..loss import DetectionLoss
from ..models import BEVFormer
from ..utils.data import DETECTION_CLASSES, NuScenesDataset, decode_boxes, move_batch_to_device
from ..utils.metrics import NuScenesDetectionMetrics
from ..contracts import BEVBatch, NuScenesSample


class _FixedSamples(Dataset):
    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.samples = [dataset[index] for index in indices]
        self.sample_tokens = [sample['sample_token'] for sample in self.samples]
        if len(set(self.sample_tokens)) != len(self.sample_tokens):
            raise ValueError("Fixed overfit samples must have distinct sample tokens.")

        if hasattr(dataset, 'manifest'):
            self.manifest = dataset.manifest

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> NuScenesSample:
        return self.samples[index]


def select_overfit_samples(dataset: Dataset, indices: Sequence[int]) -> Dataset:
    """
    Cache one to four distinct preprocessed samples in the requested order.

    Parameters
    ----------
    dataset : Dataset
        Temporal dataset returning preprocessed sample dictionaries.
    indices : Sequence[int]
        Unique in-range indices; the trainer controls whether to shuffle them.

    Returns
    -------
    Dataset
        Fixed CPU inputs and metadata, including sample tokens and any manifest.
        Model features and historical BEV states are never cached.
    """
    if not 1 <= len(indices) <= 4 or len(set(indices)) != len(indices):
        raise ValueError("Choose one to four distinct fixed sample indices.")
    if any(type(index) is not int or index < 0 or index >= len(dataset) for index in indices):
        raise ValueError("Sample indices must be inside the training dataset.")

    return _FixedSamples(dataset, indices)


def select_overfit_scene(dataset: NuScenesDataset, scene_name: Optional[str] = None) -> Dataset:
    """
    Cache every annotated keyframe of one training scene in chronological order.

    Parameters
    ----------
    dataset : NuScenesDataset
        Training partition with complete scene chains and preprocessed images.
    scene_name : str, optional
        Manifest training-scene name; defaults to the first name alphabetically.

    Returns
    -------
    Dataset
        Cached CPU samples retaining same-scene history, tokens, and manifest.
    """
    if dataset.split != 'train':
        raise ValueError("Scene overfit requires the training partition.")

    scenes = sorted(dataset.manifest.train_scenes, key=lambda scene: scene.name)
    selected = next((scene for scene in scenes if scene_name is None or scene.name == scene_name), None)
    if selected is None:
        raise ValueError("Requested scene is not in the training manifest.")

    indices = [index for index, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] == selected.token]
    records = [dataset.samples[dataset.sample_tokens[index]] for index in indices]
    if not records or records[0]['prev'] or records[-1]['next']:
        raise ValueError("Scene selection must include both ends of the annotated chain.")

    for previous, current in zip(records, records[1:]):
        if previous['next'] != current['token'] or current['prev'] != previous['token'] or previous['timestamp'] >= current['timestamp']:
            raise ValueError("Scene keyframes must form a complete chronological chain.")

    result = _FixedSamples(dataset, indices)
    result.scene_name = selected.name
    return result


@torch.no_grad()
def measure_overfit(
    model: BEVFormer,
    criterion: DetectionLoss,
    batches: Union[List[BEVBatch], DataLoader],
    per_sample: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Measure focal/L1 losses and Hungarian-matched boxes on fixed batches in FP32.

    Parameters
    ----------
    model : BEVFormer
        Model on the batches' device; its previous train/eval mode is restored.
    criterion : DetectionLoss
        Supervised criterion and matcher used by the trainer.
    batches : List[BEVBatch] or DataLoader
        Nonempty single-target batches; CPU inputs transfer one batch at a time.
    per_sample : List[Dict[str, Any]], optional
        Append token-keyed per-frame losses and matched-box diagnostics here.

    Returns
    -------
    Dict[str, Any]
        Mean component losses, mean matched xy error, fraction of matched boxes
        within 2 m, and matched class accuracy. Also includes decoded prediction
        counts, prepared-box detection metrics, and AP averaged over classes
        present after range filtering. These are training-set diagnostics, not
        official dataset scores. Matched statistics do not penalize extra boxes.
    """
    if not batches:
        raise ValueError("Overfit diagnostics require at least one batch.")

    training = model.training
    model.eval()
    try:
        with torch.autocast(device_type=next(model.parameters()).device.type, enabled=False):
            totals = {}
            distance, correct, localized, count = 0., 0., 0., 0
            detection_metric = NuScenesDetectionMetrics()
            prediction_count, target_count = 0, 0
            for raw_batch in batches:
                batch = move_batch_to_device(raw_batch, next(model.parameters()).device)
                if len(batch['targets']) != 1:
                    raise ValueError("Overfit diagnostics require one target frame per batch.")

                outputs = temporal_detection_forward(model, batch)
                losses = criterion(outputs, batch['targets'])
                decoded = model.detection_head.decode(outputs)
                detection_metric.update(batch['sample_tokens'], decoded, batch['targets'])
                prediction_count += sum(len(frame['boxes']) for frame in decoded)
                target_count += sum(len(frame['labels']) for frame in batch['targets'])
                for name, loss in losses.items():
                    totals[name] = totals.get(name, 0.) + loss.item() / len(batches)

                assignments = criterion.matcher(outputs, batch['targets'])
                boxes = decode_boxes(outputs['box_predictions'], model.config.detection_center_range)
                for item, (queries, targets) in enumerate(assignments):
                    errors = (boxes[item, queries, :2] - batch['targets'][item]['boxes'][targets, :2]).norm(dim=-1)
                    distance += errors.sum().item()
                    localized += (errors < 2).sum().item()
                    correct += (outputs['class_logits'][item, queries].argmax(-1) == batch['targets'][item]['labels'][targets]).sum().item()
                    count += len(queries)
                    if per_sample is not None:
                        per_sample.append({
                            'sample_token': batch['sample_tokens'][item],
                            'target_count': len(batch['targets'][item]['labels']),
                            'prediction_count': len(decoded[item]['boxes']),
                            'matched_count': len(queries),
                            'center_errors_m': errors.tolist(),
                            'target_ranges_m': batch['targets'][item]['boxes'][targets, :2].norm(dim=-1).tolist(),
                            'target_labels': batch['targets'][item]['labels'][targets].tolist(),
                            'predicted_labels': outputs['class_logits'][item, queries].argmax(-1).tolist(),
                            **{name: loss.item() for name, loss in losses.items()},
                            'matched_xy_error_m': errors.mean().item() if len(queries) else None,
                            'matched_recall_2m': (errors < 2).float().mean().item() if len(queries) else None,
                            'matched_class_accuracy': (outputs['class_logits'][item, queries].argmax(-1) == batch['targets'][item]['labels'][targets]).float().mean().item() if len(queries) else None
                        })

            detection_metrics = detection_metric.compute()
            present_classes = {
                box.detection_name
                for boxes in detection_metric.targets.boxes.values()
                for box in boxes
            }
            present_ap = [detection_metrics['per_class'][name]['AP'] for name in DETECTION_CLASSES if name in present_classes]
            return {
                **totals,
                'matched_count': count,
                'matched_xy_error_m': distance / max(count, 1),
                'matched_recall_2m': localized / max(count, 1),
                'matched_class_accuracy': correct / max(count, 1),
                'prediction_count': prediction_count,
                'target_count': target_count,
                'detection_metrics': detection_metrics,
                'present_class_mAP': sum(present_ap) / len(present_ap) if present_ap else None
            }
    finally:
        model.train(training)


def overfit_report(
    initial: Dict[str, Any],
    final: Dict[str, Any],
    steps: int,
    updates: int,
    precision: str,
    skipped_updates: int = 0
) -> Dict[str, Any]:
    """
    Apply the fixed overfit acceptance thresholds without changing the model.

    Parameters
    ----------
    initial : Dict[str, Any]
        Initial FP32 diagnostic measurements.
    final : Dict[str, Any]
        Final FP32 diagnostic measurements.
    steps : int
        Requested successful optimizer updates.
    updates : int
        Completed successful optimizer updates.
    precision : str
        Recorded training precision.
    skipped_updates : int
        AMP-skipped updates; any skip fails this numerical-stability diagnostic.

    Returns
    -------
    Dict[str, Any]
        Measurements, individual acceptance checks, and aggregate pass status.
    """
    checks = {
        'total_loss_halved': final['loss'] < initial['loss'] * 0.5,
        'classification_improved': final['loss_cls'] < initial['loss_cls'] * 0.7,
        'box_loss_improved': final['loss_bbox'] < initial['loss_bbox'] * 0.7,
        'center_error_halved': final['matched_xy_error_m'] < initial['matched_xy_error_m'] * 0.5,
        'majority_within_2m': final['matched_recall_2m'] >= 0.5,
        'class_accuracy_at_least_90_percent': final['matched_class_accuracy'] >= 0.9,
        'all_optimizer_steps_completed': updates == steps and skipped_updates == 0
    }
    report = {
        'initial': initial,
        'final': final, 'checks': checks,
        'passed': all(checks.values()),
        'acceptance_scope': 'loss_and_matched_boxes_only',
        'steps': updates,
        'precision': precision,
        'skipped_updates': skipped_updates
    }
    return report


def run_overfit(
    trainer: BEVFormerTrainer,
    batches: Union[List[BEVBatch], DataLoader],
    output_dir: Path,
    resume_at: Optional[int] = None,
    trainer_factory: Optional[Callable[[], BEVFormerTrainer]] = None
) -> Dict[str, Any]:
    """
    Measure a fixed subset before and after training through BEVFormerTrainer.

    Parameters
    ----------
    trainer : BEVFormerTrainer
        Configured for a fixed subset and an explicit step limit. Training may
        shuffle target samples; evaluation batches retain a fixed order.
    batches : List[BEVBatch] or DataLoader
        Matching single-target-frame batches, transferred on demand.
    output_dir : Path
        Existing directory for the final diagnostic report. Trainer artifacts
        and its resumable checkpoint remain under its own recorded run paths.
    resume_at : int, optional
        Stop at this update, rebuild the trainer, verify restored state, and continue.
    trainer_factory : Callable, optional
        Construct a fresh equivalent trainer for the checkpoint resume check.

    Returns
    -------
    Dict[str, Any]
        Acceptance checks, initial/final FP32 metrics, checkpoint location,
        trainer artifact directory, precision, update counts, and CUDA memory.
        All optimization, scaling and checkpointing belong to the trainer.
    """
    steps = trainer.train_config.max_optimizer_steps
    if steps is None or not len(batches):
        raise ValueError("Overfit requires nonempty batches and an explicit update limit.")
    if resume_at is not None and (not 0 < resume_at < steps or trainer_factory is None):
        raise ValueError("Resume verification requires an intermediate update and a trainer factory.")

    for batch in batches:
        if len(batch['targets']) != 1 or not 0 <= len(batch['targets'][0]['labels']) <= trainer.model_module.config.num_object_queries:
            raise ValueError("Each fixed batch needs one target frame fitting the query budget.")

    starting_step = trainer.optimizer_step
    if starting_step >= steps:
        raise ValueError("The run already reached its update budget; choose a larger total to continue.")
    if resume_at is not None and resume_at <= starting_step:
        raise ValueError("Resume verification must stop after the current update.")

    initial_path = output_dir / 'initial.json'
    if starting_step:
        if not initial_path.exists():
            raise ValueError("Resuming overfit requires the original initial measurements.")

        initial = json.loads(initial_path.read_text())['aggregate']
    else:
        initial_frames = []
        initial = measure_overfit(trainer.model_module, trainer.criterion, batches, initial_frames)
        initial_path.write_text(json.dumps({'aggregate': initial, 'frames': initial_frames}, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    print(json.dumps({'baseline_step': 0, 'starting_step': starting_step, **initial}), flush=True)
    if resume_at is not None:
        trainer.train_config.max_optimizer_steps = resume_at
        trainer.train()
        trainer.train_config.max_optimizer_steps = steps
        previous_peak = trainer._memory()
        resumed = trainer_factory()
        restore_overfit_checkpoint(resumed, trainer.checkpoint_path, output_dir)
        trainer = resumed
    else:
        previous_peak = {}

    trainer.train()
    if resume_at is not None or starting_step:
        verification = json.loads((output_dir / 'resume_verification.json').read_text())
        records = [json.loads(line) for line in (trainer.run_dir / 'updates.jsonl').read_text().splitlines()]
        continued = next(record for record in records if record['micro_step'] > verification['restored_micro_step'])
        verification['continued_with_expected_frame'] = continued['sample_tokens'][0] == verification['next_sample_token']
        verification['final_optimizer_step'] = trainer.optimizer_step
        if not verification['continued_with_expected_frame']:
            raise RuntimeError("Resumed training did not continue with the expected frame.")

        (output_dir / 'resume_verification.json').write_text(json.dumps(verification, indent=2) + '\n', encoding='utf-8')

    final_frames = []
    final = measure_overfit(trainer.model_module, trainer.criterion, batches, final_frames)
    (output_dir / 'per_sample_report.json').write_text(json.dumps(final_frames, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report = overfit_report(
        initial=initial,
        final=final,
        steps=steps,
        updates=trainer.optimizer_step,
        precision=trainer.train_config.precision,
        skipped_updates=trainer.skipped_updates
    )
    report.update({
        'micro_steps': trainer.micro_step,
        'checkpoint_path': trainer.checkpoint_path,
        'trainer_run_dir': str(trainer.run_dir),
        'resumed_from_step': resume_at if resume_at is not None else starting_step or None
    })
    if trainer.device.type == 'cuda':
        report['peak_allocated_mib'] = max(
            previous_peak.get('peak_allocated_mib', 0.),
            torch.cuda.max_memory_allocated(trainer.device) / 2 ** 20
        )
        report['peak_reserved_mib'] = max(
            previous_peak.get('peak_reserved_mib', 0.),
            torch.cuda.max_memory_reserved(trainer.device) / 2 ** 20
        )

    (output_dir / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


def _assert_resume_equal(expected: Any, actual: Any) -> None:
    if isinstance(expected, Tensor):
        if expected.dtype != actual.dtype or not torch.equal(expected.detach().cpu(), actual.detach().cpu()):
            raise RuntimeError("Checkpoint tensor restoration differs.")
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise RuntimeError("Checkpoint mapping restoration differs.")

        for key in expected:
            _assert_resume_equal(expected[key], actual[key])
    elif isinstance(expected, (tuple, list)):
        if len(expected) != len(actual):
            raise RuntimeError("Checkpoint sequence restoration differs.")

        for first, second in zip(expected, actual):
            _assert_resume_equal(first, second)
    elif expected != actual:
        raise RuntimeError("Checkpoint scalar restoration differs.")


def restore_overfit_checkpoint(trainer: BEVFormerTrainer, path: str, output_dir: Path) -> None:
    """
    Restore and verify a saved overfit run before continuing its original baseline.

    Parameters
    ----------
    trainer : BEVFormerTrainer
        Fresh trainer with the saved run's configuration and selected samples.
    path : str
        Trusted local checkpoint from the same overfit run.
    output_dir : Path
        Original run directory containing `initial.json`.
    """
    expected = torch.load(path, map_location='cpu', weights_only=True)
    trainer.load_checkpoint(path)
    _assert_resume_equal(expected['model_state_dict'], trainer.model_module.state_dict())
    _assert_resume_equal(expected['optimizer_state_dict'], trainer.optimizer.state_dict())
    _assert_resume_equal(expected['scaler'], trainer.scaler.state_dict())
    _assert_resume_equal(expected['rng'], _rng_state())
    for saved, current in (
        ('optimizer_step', 'optimizer_step'),
        ('micro_step', 'micro_step'),
        ('epoch', '_epoch'),
        ('batch_offset', '_batch_offset'),
        ('epoch_totals', '_epoch_totals'),
        ('skipped_updates', 'skipped_updates')
    ):
        _assert_resume_equal(expected[saved], getattr(trainer, current))

    rng = _rng_state()
    generator_state = trainer.train_loader.generator.get_state()
    try:
        next_tokens = next(trainer._train_iterator())['sample_tokens']
    finally:
        trainer.train_loader.generator.set_state(generator_state)
        _restore_rng(rng)

    verification = {
        'restored_step': trainer.optimizer_step,
        'restored_micro_step': trainer.micro_step,
        'epoch': trainer._epoch,
        'batch_offset': trainer._batch_offset,
        'next_sample_token': next_tokens[0],
        'model_optimizer_scaler_and_cursor_equal': True,
        'rng_equal': True
    }
    (output_dir / 'resume_verification.json').write_text(json.dumps(verification, indent=2) + '\n', encoding='utf-8')
