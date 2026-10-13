import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2

import torch

from .temporal import TemporalBEVState
from ..configs import DataConfig, ModelConfig
from ..models import BEVFormer
from ..utils.data import (
    ImagePreprocessor,
    NuScenesDataset,
    SceneSplitManifest,
    bevformer_collate_fn,
    move_batch_to_device
)
from ..utils.viz import _bev_camera_frame, _comparison_frame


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
    expected_sha256: Optional[str] = None
) -> BEVFormerInference:
    """
    Load a frozen detector and chronological validation data from saved settings.

    Parameters
    ----------
    checkpoint_path : str or Path
        Explicit full trainer checkpoint, including model/data contract.
    device : str
        Model device; weights and inference inputs use FP32 by default.
    dataroot : str or Path, optional
        Override only the location of the saved dataset.
    score_threshold : float, optional
        Explicit visualization override. By default preserve the saved metric
        decoding threshold; never inherit a video display threshold implicitly.
    expected_sha256 : str, optional
        Frozen experiment checkpoint digest. A mismatch fails before loading.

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
    manifest = SceneSplitManifest.from_dict(contract['val_dataset']['manifest'])
    dataset = NuScenesDataset(
        data_config.dataroot,
        manifest,
        split='validation',
        history_frames=0,
        image_transform=ImagePreprocessor(data_config.image_size, mean=data_config.mean, std=data_config.std),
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
    layout: str = 'comparison'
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
        Saved validation scene name or token. Defaults to the first by name.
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
        shows the corresponding BEV comparison beside the same camera predictions.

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
        score_threshold=score_threshold
    )
    model, dataset, data_config = inference.model, inference.dataset, inference.data_config
    manifest = dataset.manifest
    references = sorted(manifest.validation_scenes, key=lambda value: value.name)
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
        'protocol': "chronological; filtered ground truth; solid GT / dashed predictions",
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

    output_path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return output_path
