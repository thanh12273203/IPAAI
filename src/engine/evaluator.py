import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2

import torch

from .temporal import TemporalBEVState
from ..configs import DataConfig, ModelConfig
from ..models import BEVFormer
from ..utils.data import (
    CAMERA_CHANNELS,
    AdversarialReplayDataset,
    ImagePreprocessor,
    NuScenesDataset,
    SceneSplitManifest,
    bevformer_collate_fn,
    move_batch_to_device,
    replay_adversarial_observation
)
from ..utils.viz import (
    CAMERA_DISPLAY_ORDER,
    _bev_camera_frame,
    _comparison_frame,
    render_adversarial_camera_comparison
)


@dataclass(frozen=True)
class BEVFormerInference:
    """
    Shared frozen detector, chronological dataset, and checkpoint provenance.

    Notes
    -----
    `model` is in evaluation mode with frozen parameters, but its forward remains
    differentiable with respect to images. `data_config` uses one current frame
    per sample. Callers create their own `TemporalBEVState` for each evaluation arm.
    """

    model: BEVFormer
    dataset: NuScenesDataset
    data_config: DataConfig
    metadata: Dict[str, Any]


def load_bevformer_inference(
    checkpoint_path: Union[str, Path],
    *,
    device: str = 'cpu',
    dataroot: Optional[Union[str, Path]] = None,
    score_threshold: Optional[float] = None,
    expected_sha256: Optional[str] = None,
    evaluation_manifest: Optional[SceneSplitManifest] = None
) -> BEVFormerInference:
    """
    Load a frozen detector and chronological validation data from saved settings.

    Parameters
    ----------
    checkpoint_path : str or Path
        Explicit full trainer checkpoint, including model/data contract. Saved
        validation subsets retain their exact population and chronological order.
    device : str
        Model device; weights and inference inputs use FP32 by default.
    dataroot : str or Path, optional
        Override only the location of the saved dataset.
    score_threshold : float, optional
        Explicit visualization override. By default preserve the saved metric
        decoding threshold; never inherit a video display threshold implicitly.
    expected_sha256 : str, optional
        Frozen experiment checkpoint digest. A mismatch fails before loading.
    evaluation_manifest : SceneSplitManifest, optional
        Explicit inference population supplied by a verified independent
        experiment partition. Omission preserves the saved validation population.

    Returns
    -------
    BEVFormerInference
        Strictly loaded model, current-frame dataset, resolved data settings,
        and checkpoint identity. No optimizer restoration or weight downloads.
    """
    checkpoint_path = Path(checkpoint_path)
    if score_threshold is not None and (not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1):
        raise ValueError("`score_threshold` must be finite and within [0, 1].")

    with checkpoint_path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("Checkpoint SHA256 does not match the frozen experiment.")

        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=True)
        after = os.fstat(stream.fileno())

    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Checkpoint changed while loading; use a stable checkpoint.")
    if checkpoint.get('format') != 'bevformer_trainer_v1':
        raise ValueError("Use a full checkpoint from BEVFormer/checkpoints, not bare weights from best/.")

    contract = checkpoint['contract']
    model_config = ModelConfig(**contract['model'])
    if score_threshold is not None:
        model_config = replace(model_config, detection_score_threshold=score_threshold)

    data_config = replace(DataConfig(**contract['data']), history_frames=0, batch_size=1, num_workers=0)
    if dataroot is not None:
        data_config = replace(data_config, dataroot=str(dataroot))

    model_config.validate_data_config(data_config)
    transform = ImagePreprocessor(data_config.image_size, mean=data_config.mean, std=data_config.std)
    if evaluation_manifest is None:
        dataset = NuScenesDataset.from_identity(
            contract['val_dataset'],
            data_config.dataroot,
            image_transform=transform,
            filter_empty_boxes=data_config.filter_empty_boxes
        )
    else:
        dataset = NuScenesDataset(
            dataroot=data_config.dataroot,
            manifest=evaluation_manifest,
            split='validation',
            history_frames=0,
            image_transform=transform,
            filter_empty_boxes=data_config.filter_empty_boxes
        )

    model = BEVFormer(model_config, initialize_backbone=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(torch.device(device)).eval().requires_grad_(False)
    return BEVFormerInference(
        model,
        dataset,
        data_config,
        {
            'checkpoint': str(checkpoint_path.resolve()),
            'checkpoint_sha256': digest,
            'optimizer_step': checkpoint.get('optimizer_step'),
            'epoch': checkpoint.get('epoch'),
            'model': asdict(model_config),
            'data': asdict(data_config)
        }
    )


def export_comparison_video(
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    scene: Optional[str] = None,
    dataroot: Optional[Union[str, Path]] = None,
    device: str = 'cpu',
    score_threshold: float = 0.3,
    fps: float = 2.0,
    max_frames: Optional[int] = None,
    layout: str = 'comparison',
    evaluation_manifest: Optional[SceneSplitManifest] = None
) -> Path:
    """
    Export synchronized ground-truth and prediction camera mosaics to MP4.

    Parameters
    ----------
    checkpoint_path : str or Path
        Full BEVFormer trainer checkpoint containing weights and saved contract.
    output_path : str or Path
        New MP4 destination; existing files are never overwritten.
    scene : str, optional
        Scene name or token represented in the saved evaluation population.
        Defaults to the first represented scene by name.
    dataroot : str or Path, optional
        Relocated dataset root; all other data settings come from the checkpoint.
    device : str
        Inference device, default CPU. Execution uses FP32 and chronological BEV.
    score_threshold : float
        Minimum decoded prediction confidence, in [0, 1].
    fps : float
        Playback rate; 2 fps approximates annotated nuScenes keyframe cadence.
    max_frames : int, optional
        Export only this many frames from the beginning of the chosen scene.
    layout : str
        'comparison' shows camera ground truth beside predictions; 'bev-camera'
        shows a square BEV prediction panel matching the six-camera grid height.
    evaluation_manifest : SceneSplitManifest, optional
        Explicit inference population supplied by a verified independent
        experiment partition. Omission preserves the saved validation population.

    Returns
    -------
    Path
        Completed MP4 path. An adjacent JSON records settings and frame tokens.

    Notes
    -----
    Ground truth follows the saved sensor-point and perception-range filters.
    This is qualitative evaluation, not an official nuScenes metric calculation.
    No optimizer state is restored and pretrained weights are never downloaded.
    """
    checkpoint_path, output_path = Path(checkpoint_path), Path(output_path)
    if layout not in ('comparison', 'bev-camera'):
        raise ValueError("`layout` must be 'comparison' or 'bev-camera'.")

    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1:
        raise ValueError("Require positive finite `fps` and `score_threshold` in [0, 1].")
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("`max_frames` must be a positive integer.")
    if output_path.suffix.lower() != '.mp4':
        raise ValueError("Output must have an .mp4 extension.")
    if output_path.exists() or output_path.with_suffix('.json').exists():
        raise FileExistsError(f"Output already exists: {output_path}")

    inference = load_bevformer_inference(
        checkpoint_path,
        device=device,
        dataroot=dataroot,
        score_threshold=score_threshold,
        evaluation_manifest=evaluation_manifest
    )
    model, dataset, data_config = inference.model, inference.dataset, inference.data_config
    manifest = dataset.manifest
    present_scenes = {dataset.samples[token]['scene_token'] for token in dataset.sample_tokens}
    references = sorted(
        [reference for reference in manifest.selected_scenes if reference.token in present_scenes],
        key=lambda value: value.name
    )
    selected = next((value for value in references if scene in (value.name, value.token)), None) if scene else next(iter(references), None)
    if selected is None:
        raise ValueError(f"No matching validation scene: {scene!r}")

    indices = [index for index, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] == selected.token]
    indices = indices[:max_frames]
    if not indices:
        raise ValueError("Selected scene has no frames.")

    metadata = {
        **inference.metadata,
        'scene': asdict(selected),
        'device': device,
        'precision': 'fp32',
        'fps': fps,
        'score_threshold': score_threshold,
        'layout': layout,
        'camera_display_order': list(CAMERA_DISPLAY_ORDER),
        'protocol': "chronological clean observations; predictions only" if layout == 'bev-camera' else "chronological; filtered ground truth; solid GT / dashed predictions",
        'frames': []
    }
    state = TemporalBEVState()
    writer = None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.inference_mode():
            for position, index in enumerate(indices):
                batch = bevformer_collate_fn([dataset[index]], config=data_config)
                output = state.forward(model, move_batch_to_device(batch, torch.device(device)))
                prediction = model.detection_head.decode(output)[0]
                timestamp = int(batch['timestamps'][0, -1])
                if position == 0:
                    first_timestamp = timestamp

                caption = f"{selected.name} | frame {position + 1}/{len(indices)} | {(timestamp - first_timestamp) / 1e6:.2f}s | playback {fps:g} fps"
                render_frame = _bev_camera_frame if layout == 'bev-camera' else _comparison_frame
                frame = render_frame(batch, prediction, data_config, caption, score_threshold)
                if writer is None:
                    metadata['video_size'] = [frame.shape[1], frame.shape[0]]
                    if layout == 'bev-camera':
                        side = frame.shape[1] - 960
                        metadata['panel_geometry'] = {
                            'bev_xywh': [0, 76, side, side],
                            'camera_grid_xywh': [side, 76, 960, side]
                        }
                        metadata['bev_display'] = {
                            'horizontal': '-ego_y',
                            'vertical': 'ego_x',
                            'forward': 'up'
                        }
                        metadata['prediction_style'] = {
                            'outlines': 'solid',
                            'labels': 'class_and_confidence',
                            'legend_footer': False
                        }

                    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV could not open the MP4 encoder.")

                writer.write(frame)
                metadata['frames'].append(
                    {
                        'sample_token': batch['sample_tokens'][0],
                        'timestamp': timestamp,
                        'ground_truth_count': len(batch['targets'][0]['boxes']),
                        'prediction_count': len(prediction['boxes'])
                    }
                )
                print(f"Exported {position + 1}/{len(indices)} frames", flush=True)
    except BaseException:
        if writer is not None:
            writer.release()
            output_path.unlink(missing_ok=True)

        raise
    finally:
        if writer is not None:
            writer.release()

    metadata['video_duration_seconds'] = len(metadata['frames']) / fps
    output_path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return output_path


def export_adversarial_prediction_videos(
    corpus: Path,
    scenes: List[str],
    output_dir: Path,
    weights_path: Optional[Path] = None,
    device: str = 'cpu',
    score_threshold: float = 0.3,
    dataroot: Optional[Path] = None,
    fps: float = 2.0,
    max_frames: Optional[int] = None
) -> List[Path]:
    """
    Run saved best weights on clean and attacked CAM_FRONT video segments.

    Parameters
    ----------
    corpus : Path
        Completed, replayable isolated-frame attack corpus.
    scenes : List[str]
        Scene names or tokens; each scene starts with empty temporal memory.
    output_dir : Path
        MP4 and provenance destination. Existing exports are never overwritten.
    weights_path : Path, optional
        Bare state dictionary; defaults to the frozen training run's best save.
    device : str
        FP32 inference device.
    score_threshold : float
        Shared visualization confidence cutoff, applied after decoding.
    dataroot : Path, optional
        Override only the dataset location; source hashes must still match.
    fps : float
        Playback rate; two frames per second matches annotated keyframes.
    max_frames : int, optional
        Export only the first N frames, preserving their chronological history.

    Returns
    -------
    List[Path]
        Synchronized comparison MP4s at the selected playback rate.

    Notes
    -----
    Both observations use the same clean history. Only the clean candidate is
    committed. The attack is replayed unchanged, even when these best weights
    differ from the checkpoint used to generate it. This is then a transfer
    visualization, not the frozen corpus's original white-box evaluation.
    """
    if not 0 <= score_threshold <= 1:
        raise ValueError("Score threshold must be between zero and one.")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Playback frame rate must be positive and finite.")
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("Frame limit must be a positive integer.")
    if not scenes or len(scenes) != len(set(scenes)):
        raise ValueError("Select unique scene names or tokens.")

    manifest = json.loads((corpus / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['provenance']['config']['protocol'] != 'isolated':
        raise ValueError("This comparison currently supports isolated clean-history corpora only.")

    source_path = manifest['provenance']['config']['evaluation']['source_path']
    source = json.loads(Path(source_path).read_text(encoding='utf-8'))
    checkpoint = Path(source['checkpoint_path'])
    weights_path = weights_path or checkpoint.parent.parent / 'best' / checkpoint.name
    if not weights_path.is_file():
        raise FileNotFoundError("Best weights are missing; provide --weights-path explicitly.")

    print("Loading checkpoint configuration and nuScenes metadata...", flush=True)
    inference = load_bevformer_inference(
        checkpoint,
        device=device,
        dataroot=dataroot,
        expected_sha256=source['checkpoint_sha256']
    )
    model, dataset, config = inference.model, inference.dataset, inference.data_config
    with weights_path.open('rb') as stream:
        weights_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        weights = torch.load(stream, map_location='cpu', weights_only=True)

    frozen_weights = model.state_dict()
    same_weights = weights.keys() == frozen_weights.keys() and all(
        torch.equal(value.cpu(), weights[name]) for name, value in frozen_weights.items()
    )
    model.load_state_dict(weights, strict=True)
    del weights, frozen_weights
    transform = ImagePreprocessor(config.image_size, mean=config.mean, std=config.std)
    dataset.image_transform = transform.resize_rgb
    replay = AdversarialReplayDataset(dataset, corpus, source['checkpoint_sha256'])
    references = {item.name: item.token for item in dataset.manifest.validation_scenes}
    selected = []
    for scene in scenes:
        if Path(scene).name != scene or scene in ('.', '..'):
            raise ValueError("Scene must be a name or token, not a path.")

        token = references.get(scene, scene)
        positions = [i for i, record in enumerate(replay.records) if record['scene_token'] == token][:max_frames]
        if not positions:
            raise ValueError(f"Scene is absent from the attack corpus: {scene}")

        destination = output_dir / f'{scene}-predictions.mp4'
        if destination.exists() or destination.with_suffix('.json').exists():
            raise FileExistsError(f"Comparison already exists: {destination}")

        selected.append((scene, token, positions, destination))

    camera = CAMERA_CHANNELS.index('CAM_FRONT')
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for scene, token, positions, destination in selected:
        state = TemporalBEVState()
        writer = None
        records = []
        try:
            with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, enabled=False):
                for position in positions:
                    record = replay.records[position]
                    clean = dataset[replay.indices[position]]
                    attacked = replay_adversarial_observation(corpus, clean, record, 'pgd')
                    batch = move_batch_to_device(bevformer_collate_fn([clean], config), torch.device(device))
                    clean_batch = {**batch, 'images': transform.normalize(batch['images'][:, -1]).unsqueeze(1)}
                    attack_batch = {
                        **batch,
                        'images': transform.normalize(attacked['images'].to(device)).unsqueeze(1)
                    }
                    clean_candidate = state.candidate(model, clean_batch)
                    attack_candidate = state.candidate(model, attack_batch)
                    predictions = (
                        model.detection_head.decode(clean_candidate.output)[0],
                        model.detection_head.decode(attack_candidate.output)[0]
                    )
                    frame = render_adversarial_camera_comparison(
                        (clean['images'][0, camera], attacked['images'][0, camera]),
                        predictions,
                        batch,
                        camera,
                        f"{scene} | CAM_FRONT | frame {record['frame_index']} | clean history | best validation-loss weights",
                        score_threshold
                    )
                    state.commit(clean_candidate)
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(destination),
                            cv2.VideoWriter_fourcc(*'mp4v'),
                            fps,
                            (frame.shape[1], frame.shape[0])
                        )
                        if not writer.isOpened():
                            raise RuntimeError("Could not open MP4 encoder.")

                    writer.write(frame)
                    records.append({
                        'sample_token': record['sample_token'],
                        'timestamp': record['timestamp'],
                        'predictions': {
                            arm: {key: value.cpu().tolist() for key, value in prediction.items()}
                            for arm, prediction in zip(('clean', 'pgd'), predictions)
                        }
                    })
                    print(f"{scene}: exported {len(records)}/{len(positions)} frames", flush=True)
        except BaseException:
            if writer is not None:
                writer.release()
                writer = None

            destination.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.release()

        metadata = {
            'corpus': str(corpus),
            'attack_checkpoint_sha256': source['checkpoint_sha256'],
            'inference_weights': str(weights_path),
            'inference_weights_sha256': weights_digest,
            'same_weights_as_attack_model': same_weights,
            'scene_token': token,
            'camera': 'CAM_FRONT',
            'protocol': 'isolated_clean_history',
            'precision': 'fp32',
            'device': device,
            'fps': fps,
            'score_threshold': score_threshold,
            'frames': records
        }
        destination.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        results.append(destination)

    return results
