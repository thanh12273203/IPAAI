import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union, cast

from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.utils import center_distance
from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.constants import ATTRIBUTE_NAMES
from nuscenes.eval.detection.data_classes import DetectionBox

import torch
from torch import Tensor

from .data.nuscenes_dataset import DETECTION_CLASSES
from ..contracts import DetectionData, DetectionMetrics, OfficialDetectionMetrics


class NuScenesDetectionMetrics:
    """
    Accumulate prepared ego-frame detections using nuScenes metric algorithms.

    Parameters
    ----------
    evaluate_velocity : bool
        Require predicted and target velocities and report mAVE when True.
    evaluate_attributes : bool
        Require predicted and target attribute names and report mAAE when True.

    Notes
    -----
    This diagnostic API consumes metric xyz/wlh/yaw boxes in the same current
    ego frame, not encoded training boxes. It uses official AP interpolation,
    score-ordered greedy distance matching, TP averaging, and class exclusions.
    Class range filtering uses ego xy distance. Missing classes retain official
    zero AP / no-match error behavior. Predictions are pooled across samples
    before computing metrics, never averaged as batch mAP.
    Dataset-specific zero-point and bicycle-rack filtering must occur upstream.
    Use `evaluate_nuscenes_detection` for full official dataset evaluation.
    Without both velocity and attributes, NDS is unavailable rather than filled
    with fabricated predictions or a nonstandard reduced-metric score.
    """

    def __init__(self, evaluate_velocity: bool = False, evaluate_attributes: bool = False) -> None:
        if type(evaluate_velocity) is not bool or type(evaluate_attributes) is not bool:
            raise ValueError("Metric availability settings must be Boolean.")

        self.evaluate_velocity = evaluate_velocity
        self.evaluate_attributes = evaluate_attributes
        self.config = config_factory('detection_cvpr_2019')
        self.reset()

    def reset(self) -> None:
        """
        Clear all accumulated samples without changing evaluation settings.
        """
        self.predictions = EvalBoxes()
        self.targets = EvalBoxes()

    def _convert(self, token: str, data: DetectionData, prediction: bool) -> List[DetectionBox]:
        boxes, labels = data['boxes'], data['labels']
        if not isinstance(boxes, Tensor) or boxes.ndim != 2 or boxes.shape[1] != 7 or not boxes.is_floating_point():
            raise ValueError("Metric boxes must be floating `[N, 7]` in current-ego coordinates.")
        if not torch.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
            raise ValueError("Metric boxes must be finite with positive dimensions.")
        if (
            not isinstance(labels, Tensor)
            or labels.shape != (len(boxes),)
            or labels.dtype != torch.int64
            or ((labels < 0) | (labels >= 10)).any()
        ):
            raise ValueError("Labels must be int64 `[N]` in `[0, 9]`.")
        if prediction and len(boxes) > self.config.max_boxes_per_sample:
            raise ValueError("nuScenes permits at most 500 predictions per sample.")

        scores = data.get('scores') if prediction else torch.ones(len(boxes))
        if (
            not isinstance(scores, Tensor)
            or scores.shape != (len(boxes),)
            or not scores.is_floating_point()
            or not torch.isfinite(scores).all()
            or ((scores < 0) | (scores > 1)).any()
        ):
            raise ValueError("Prediction scores must be finite `[N]` probabilities in `[0, 1]`.")

        velocities = data.get('velocities')
        if self.evaluate_velocity and len(boxes):
            if (
                not isinstance(velocities, Tensor)
                or velocities.shape != (len(boxes), 2)
                or not velocities.is_floating_point()
                or not torch.isfinite(velocities).all()
            ):
                raise ValueError("Velocity evaluation requires finite ego-frame `velocities` `[N, 2]` in meters/second.")

        attributes = data.get('attributes')
        if self.evaluate_attributes and len(boxes):
            if not isinstance(attributes, (list, tuple)) or len(attributes) != len(boxes):
                raise ValueError("Attribute evaluation requires one attribute string per box.")

        converted = []
        for index, (box, label, score) in enumerate(zip(
            boxes.detach().double().cpu().tolist(),
            labels.cpu().tolist(),
            scores.detach().cpu().tolist()
        )):
            name = DETECTION_CLASSES[label]
            attribute = cast(Sequence[str], attributes)[index] if self.evaluate_attributes else ''
            if self.evaluate_attributes:
                allowed_prefix = 'pedestrian.' if name == 'pedestrian' else 'cycle.' if name in ('bicycle', 'motorcycle') else 'vehicle.'
                applicable = name not in ('barrier', 'traffic_cone')
                if applicable and (attribute not in ATTRIBUTE_NAMES or not attribute.startswith(allowed_prefix)):
                    raise ValueError("Attribute name must be valid for the detection class.")
                if not applicable and attribute != '':
                    raise ValueError("Barriers and traffic cones must have an empty attribute.")

            if math.hypot(box[0], box[1]) >= self.config.class_range[name]:
                continue

            # Disabled quantities only satisfy the devkit container API; their metric curves are never used or reported.
            velocity = tuple(cast(Tensor, velocities)[index].detach().cpu().tolist()) if self.evaluate_velocity else (0., 0.)
            converted.append(DetectionBox(
                sample_token=token,
                translation=tuple(box[:3]),
                size=tuple(box[3:6]),
                rotation=(math.cos(box[6] / 2), 0., 0., math.sin(box[6] / 2)),
                velocity=velocity,
                ego_translation=tuple(box[:3]),
                detection_name=name,
                detection_score=float(score),
                attribute_name=attribute
            ))

        return converted

    def update(
        self,
        sample_tokens: Sequence[str],
        predictions: Sequence[DetectionData],
        targets: Sequence[DetectionData]
    ) -> None:
        """
        Add unique samples, validating the whole batch before modifying state.

        Parameters
        ----------
        sample_tokens : Sequence[str]
            Unique annotated sample tokens; duplicate evaluation is rejected.
        predictions : Sequence[DetectionData]
            Decoded `boxes` `[N, 7]`, `labels` `[N]`, and `scores` `[N]`.
            Optional `velocities` `[N, 2]` and `attributes` List[str] are
            required on nonempty frames when their metrics are enabled.
        targets : Sequence[DetectionData]
            Ground-truth metric `boxes` and `labels`, plus enabled optional
            fields. Boxes and velocities must share the prediction ego frame.
            This accepts the collator's target dictionary; extra keys are ignored.
        """
        if isinstance(sample_tokens, str) or len(sample_tokens) != len(predictions) or len(sample_tokens) != len(targets):
            raise ValueError("Tokens, prediction frames, and target frames must have equal lengths.")
        if any(not isinstance(token, str) or not token for token in sample_tokens):
            raise ValueError("Sample tokens must be nonempty strings.")
        if len(set(sample_tokens)) != len(sample_tokens) or set(sample_tokens).intersection(self.targets.sample_tokens):
            raise ValueError("Duplicate sample tokens would bias evaluation.")

        prepared = [
            (token, self._convert(token, prediction, True), self._convert(token, target, False))
            for token, prediction, target in zip(sample_tokens, predictions, targets)
        ]
        for token, prediction, target in prepared:
            self.predictions.add_boxes(token, prediction)
            self.targets.add_boxes(token, target)

    def compute(self) -> DetectionMetrics:
        """
        Calculate dataset-aggregated mAP, TP errors, and available NDS.

        Returns
        -------
        DetectionMetrics
            `mAP`, `mATE`, `mASE`, `mAOE`, `mAVE`, `mAAE`, `NDS`, and per-class
            AP/TP details. Unavailable or class-inapplicable metrics are None.
            Values use official distance thresholds `[0.5, 1, 2, 4]` meters,
            2-meter TP matching, and 0.1 minimum precision/recall. `protocol`
            identifies prepared-box diagnostics, not official dataset scoring.
        """
        if not self.targets.sample_tokens:
            raise ValueError("Add at least one sample before computing metrics.")

        names = {
            'mATE': 'trans_err',
            'mASE': 'scale_err',
            'mAOE': 'orient_err',
            'mAVE': 'vel_err',
            'mAAE': 'attr_err'
        }
        per_class = {}
        for name in self.config.class_names:
            curves = {
                distance: accumulate(self.targets, self.predictions, name, center_distance, distance)
                for distance in self.config.dist_ths
            }
            aps = {
                distance: calc_ap(curve, self.config.min_recall, self.config.min_precision)
                for distance, curve in curves.items()
            }
            errors = {}
            for label, metric in names.items():
                unavailable = (label == 'mAVE' and not self.evaluate_velocity) or (label == 'mAAE' and not self.evaluate_attributes)
                excluded = (name == 'traffic_cone' and label in ('mAOE', 'mAVE', 'mAAE')) or (name == 'barrier' and label in ('mAVE', 'mAAE'))
                errors[label] = None if unavailable or excluded else calc_tp(curves[self.config.dist_th_tp], self.config.min_recall, metric)

            per_class[name] = {'AP': sum(aps.values()) / len(aps), 'AP_by_distance': aps, **errors}

        result = cast(Dict[str, Optional[float]], {'mAP': sum(values['AP'] for values in per_class.values()) / len(per_class)})
        for label in names:
            values = [metrics[label] for metrics in per_class.values() if metrics[label] is not None]
            result[label] = sum(values) / len(values) if values else None

        result['NDS'] = None
        if self.evaluate_velocity and self.evaluate_attributes:
            result['NDS'] = (5 * cast(float, result['mAP']) + sum(max(0., 1 - cast(float, result[label])) for label in names)) / 10

        return cast(DetectionMetrics, {
            **result,
            'per_class': per_class,
            'num_samples': len(self.targets.sample_tokens),
            'protocol': 'prepared_ego_boxes_with_class_range_filter',
            'config': self.config.serialize()
        })


def evaluate_nuscenes_detection(
    result_path: Union[str, Path],
    dataroot: Union[str, Path],
    output_dir: Union[str, Path],
    version: str = 'v1.0-trainval',
    eval_set: str = 'val'
) -> OfficialDetectionMetrics:
    """
    Run the official evaluator on a complete nuScenes-format results file.

    Parameters
    ----------
    result_path : str or Path
        JSON predictions in global coordinates with velocity and attributes,
        covering every sample in the requested official split, including empties.
    dataroot : str or Path
        nuScenes metadata root for the selected version.
    output_dir : str or Path
        Directory for official metric JSON artifacts; plots are disabled.
    version : str
        Installed dataset release.
    eval_set : str
        Official evaluation split supported by that release.

    Returns
    -------
    OfficialDetectionMetrics
        Official summary with `mean_ap`, `tp_errors`, and `nd_score`. Uses the
        devkit's dataset filtering, including zero-point and bicycle-rack rules.
        This entry point requires full-format predictions; it does not invent
        missing velocity/attribute fields or convert local ego boxes implicitly.
    """
    from nuscenes import NuScenes
    from nuscenes.eval.detection.evaluate import NuScenesEval

    dataset = NuScenes(version=version, dataroot=str(dataroot), verbose=False)
    evaluator = NuScenesEval(
        nusc=dataset,
        config=config_factory('detection_cvpr_2019'),
        result_path=str(result_path),
        eval_set=eval_set,
        output_dir=str(output_dir),
        verbose=False
    )
    return cast(OfficialDetectionMetrics, evaluator.main(plot_examples=0, render_curves=False))
