import math
from typing import Dict, List, Optional, Sequence, Tuple, cast

from nuscenes.eval.detection.config import config_factory

import torch
from torch import Tensor, nn

from ..utils.data import DETECTION_CLASSES, decode_boxes
from ..contracts import (
    DetectionData,
    LocalizationReport,
    LocalizationSummary,
    LocalizationTargetResult,
    TargetAssociation
)


def _matches(predictions: Dict[str, Tensor], targets: DetectionData, distance: float) -> List[Tuple[int, int]]:
    ranges = config_factory('detection_cvpr_2019').class_range
    used_targets, used_queries, matches = set(), set(), []
    for index in predictions['scores'].argsort(descending=True, stable=True).tolist():
        label = int(predictions['labels'][index])
        query = int(predictions['query_indices'][index])
        box = predictions['boxes'][index]
        if query in used_queries or float(box[:2].norm()) >= ranges[DETECTION_CLASSES[label]]:
            continue

        candidates = [
            target for target in range(len(targets['labels']))
            if target not in used_targets
            and int(targets['labels'][target]) == label
            and float(targets['boxes'][target, :2].norm()) < ranges[DETECTION_CLASSES[label]]
        ]
        if not candidates:
            continue

        errors = (targets['boxes'][candidates, :2] - box[:2]).norm(dim=-1)
        nearest = int(errors.argmin())
        if float(errors[nearest]) < distance:
            target = candidates[nearest]
            matches.append((index, target))
            used_targets.add(target)
            used_queries.add(query)

    return matches


@torch.no_grad()
def match_clean_targets(predictions: Dict[str, Tensor], targets: DetectionData, distance: float = 2.0, orientation: bool = False) -> List[TargetAssociation]:
    """
    Associate clean detections with unique same-class targets in metric ego xy.

    Parameters
    ----------
    predictions : Dict[str, Tensor]
        Decoded boxes, labels, scores, and raw query indices.
    targets : Dict[str, Tensor]
        Prepared ego-frame boxes and labels.
    distance : float
        Strict positive distance threshold in meters; class-range limits apply.
    orientation : bool
        Exclude traffic cones from the returned associations.

    Returns
    -------
    List[TargetAssociation]
        Fixed query indices, target indices, and labels, ordered by clean score.
    """
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("Matching distance must be finite and positive.")

    pairs = _matches(predictions, targets, distance)
    return [
        {'query_index': int(predictions['query_indices'][prediction]), 'target_index': target, 'label': int(targets['labels'][target])}
        for prediction, target in pairs
        if not orientation or DETECTION_CLASSES[int(targets['labels'][target])] != 'traffic_cone'
    ]


class FixedLocalizationObjective(nn.Module):
    """
    Attack fixed clean true-positive query associations in the current ego frame.

    Parameters
    ----------
    clean_decoded : Dict[str, Tensor]
        Clean thresholded detections, including original query indices.
    targets : Dict[str, Tensor]
        Prepared metric boxes and class labels for one current frame.
    center_range : Tuple[float, ...]
        Saved normalization bounds used to decode predicted centers.
    objective : str
        `planar_center` maximizes mean Euclidean xy error in meters.
        `orientation` maximizes mean `1 - cos(k * yaw_difference)`, with `k=2`
        for pi-periodic barriers and `k=1` otherwise. Traffic cones are excluded.
    match_distance : float
        Strict planar distance threshold in meters for clean association and
        final target survival. Greedy score ordering enforces unique targets
        and unique queries and applies nuScenes class-range limits.

    target_index : int, optional
        Restrict the fixed clean associations to this target for a patch attack.
        The target must already have an eligible clean association.

    Notes
    -----
    By default, all eligible clean detections are attacked jointly, regardless
    of which camera sees them. With `target_index`, only that selected object
    contributes. Associations and targets remain fixed within a trial.
    No eligible targets produce differentiable zero; runners skip optimization
    and report this condition explicitly. No velocity objective is used.
    """

    queries: Tensor
    target_boxes: Tensor
    harmonics: Tensor

    def __init__(
        self,
        clean_decoded: Dict[str, Tensor],
        targets: DetectionData,
        center_range: Tuple[float, ...],
        objective: str,
        match_distance: float = 2.0,
        target_index: Optional[int] = None
    ) -> None:
        super().__init__()
        if objective not in ('planar_center', 'orientation'):
            raise ValueError("Unknown localization objective.")
        if not math.isfinite(match_distance) or match_distance <= 0:
            raise ValueError("Localization matching distance must be finite and positive.")

        self.objective, self.center_range, self.match_distance = objective, center_range, match_distance
        with torch.no_grad():
            self.associations = match_clean_targets(clean_decoded, targets, match_distance, objective == 'orientation')
            if target_index is not None:
                if type(target_index) is not int:
                    raise ValueError("Patch target index must be an integer.")

                self.associations = [pair for pair in self.associations if pair['target_index'] == target_index]
                if len(self.associations) != 1:
                    raise ValueError("Patch target requires an eligible clean association.")

            device = targets['boxes'].device
            self.register_buffer('queries', torch.tensor([pair['query_index'] for pair in self.associations], dtype=torch.long, device=device))
            selected = [pair['target_index'] for pair in self.associations]
            self.register_buffer('target_boxes', targets['boxes'][selected].detach().clone().float())
            self.register_buffer('harmonics', torch.tensor([2.0 if DETECTION_CLASSES[pair['label']] == 'barrier' else 1.0 for pair in self.associations], device=device))

    def forward(self, predictions: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> Tensor:
        """
        Return the mean fixed-association error for gradient ascent.

        Parameters
        ----------
        predictions : Dict[str, Tensor]
            Raw final decoder outputs for one frame.
        targets : List[Dict[str, Tensor]]
            Uniform objective interface; the clean bound targets are used.

        Returns
        -------
        Tensor
            Differentiable scalar; meters for position, bounded cosine error
            for orientation. The objective never reassigns queries.
        """
        encoded = predictions['box_predictions'].float()
        if encoded.ndim != 3 or encoded.shape[0] != 1 or encoded.shape[-1] != 8 or not torch.isfinite(encoded).all():
            raise ValueError("Localization requires finite encoded boxes `[1, Q, 8]`.")
        if len(self.queries) == 0:
            return encoded.sum() * 0

        boxes = decode_boxes(encoded[0, self.queries], self.center_range)
        if self.objective == 'planar_center':
            return (boxes[:, :2] - self.target_boxes[:, :2]).norm(dim=-1).mean()

        return (1 - torch.cos(self.harmonics * (boxes[:, 6] - self.target_boxes[:, 6]))).mean()


def evaluate_localization_targets(
    predictions: Dict[str, Tensor],
    targets: DetectionData,
    associations: Sequence[TargetAssociation],
    match_distance: float
) -> LocalizationReport:
    """
    Measure survival of attacked targets using all final decoded queries.

    Parameters
    ----------
    predictions : Dict[str, Tensor]
        Thresholded decoded predictions in the current ego frame.
    targets : Dict[str, Tensor]
        Full prepared target set, including objects not selected for attack.
    associations : List[TargetAssociation]
        Fixed clean target/query associations saved by the objective.
    match_distance : float
        Same strict planar matching threshold used for clean associations.

    Returns
    -------
    Dict
        Per-target survival, replacement query identity, and conditional errors.
        Missing detections remain explicit with null errors, never zero errors.
    """
    matches = {target: prediction for prediction, target in _matches(predictions, targets, match_distance)}
    records = []
    for pair in associations:
        target = pair['target_index']
        prediction = matches.get(target)
        record = LocalizationTargetResult(
            **pair,
            survived=prediction is not None,
            final_query_index=None,
            translation_error_m=None,
            orientation_error_rad=None
        )
        if prediction is not None:
            box, reference = predictions['boxes'][prediction], targets['boxes'][target]
            record['final_query_index'] = int(predictions['query_indices'][prediction])
            record['translation_error_m'] = float((box[:2] - reference[:2]).norm())
            name = DETECTION_CLASSES[pair['label']]
            if name != 'traffic_cone':
                period = math.pi if name == 'barrier' else 2 * math.pi
                record['orientation_error_rad'] = abs((float(box[6] - reference[6]) + period / 2) % period - period / 2)

        records.append(record)

    return {'num_targets': len(records), 'survivors': sum(row['survived'] for row in records), 'targets': records}


def summarize_localization(reports: List[LocalizationReport]) -> LocalizationSummary:
    """
    Pool target survival counts and survivor-only localization errors.

    Parameters
    ----------
    reports : List[LocalizationReport]
        Frame reports returned by `evaluate_localization_targets`.

    Returns
    -------
    Dict
        Counts, survival fraction, and explicitly conditional mean errors.
        Empty eligible sets and absent surviving orientations produce null means.
    """
    rows = [target for report in reports for target in report['targets']]
    survivors = sum(row['survived'] for row in rows)
    result = {
        'eligible_targets': len(rows),
        'survivors': survivors,
        'disappeared': len(rows) - survivors,
        'survival_rate': survivors / len(rows) if rows else None
    }
    for field in ('translation_error_m', 'orientation_error_rad'):
        values = [value for row in rows if (value := row[field]) is not None]
        result[f'mean_survivor_{field}'] = sum(values) / len(values) if values else None
        result[f'num_{field}_observations'] = len(values)

    return cast(LocalizationSummary, result)
