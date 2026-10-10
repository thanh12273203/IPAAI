import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional, Union

import cv2

import torch

from . import TemporalBEVState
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

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'bevformer_trainer_v1':
        raise ValueError("Use a full checkpoint from BEVFormer/checkpoints, not bare weights from best/.")

    contract = checkpoint['contract']
    model_config = replace(ModelConfig(**contract['model']), detection_score_threshold=score_threshold)
    data_config = replace(DataConfig(**contract['data']), history_frames=0, batch_size=1, num_workers=0)
    if dataroot is not None:
        data_config = replace(data_config, dataroot=str(dataroot))

    model_config.validate_data_config(data_config)
    manifest = SceneSplitManifest.from_dict(contract['val_dataset']['manifest'])
    references = sorted(manifest.validation_scenes, key=lambda value: value.name)
    selected = next((value for value in references if scene in (value.name, value.token)), None) if scene else next(iter(references), None)
    if selected is None:
        raise ValueError(f"No matching validation scene: {scene!r}")

    print(f"Checkpoint: {checkpoint_path} | update {checkpoint.get('optimizer_step')} | device {device}", flush=True)
    print(f"Loading validation data for {selected.name}...", flush=True)
    dataset = NuScenesDataset(
        data_config.dataroot,
        manifest,
        split='validation',
        history_frames=0,
        image_transform=ImagePreprocessor(data_config.image_size, mean=data_config.mean, std=data_config.std),
        filter_empty_boxes=data_config.filter_empty_boxes
    )
    indices = [index for index, token in enumerate(dataset.sample_tokens) if dataset.samples[token]['scene_token'] == selected.token]
    indices = indices[:max_frames]
    if not indices:
        raise ValueError("Selected scene has no frames.")

    model = BEVFormer(model_config, initialize_backbone=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(torch.device(device)).eval()
    metadata = {
        'checkpoint': str(checkpoint_path.resolve()),
        'optimizer_step': checkpoint.get('optimizer_step'),
        'epoch': checkpoint.get('epoch'),
        'scene': asdict(selected),
        'device': device,
        'precision': 'fp32',
        'fps': fps,
        'score_threshold': score_threshold,
        'layout': layout,
        'model': asdict(model_config),
        'data': asdict(data_config),
        'protocol': "chronological; filtered ground truth; solid GT / dashed predictions",
        'frames': []
    }
    del checkpoint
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
