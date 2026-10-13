import csv
import json
import math
import shutil
import statistics
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

import torch
from torch import Tensor

from ..configs import PGDConfig, PGDCorpusConfig, RobustnessEvaluationConfig
from ..utils import NuScenesDetectionMetrics
from ..utils.data import artifact_sha256
from ..contracts import DistributionSummary


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _contract(provenance: Dict[str, Any]) -> Dict[str, Any]:
    contract = json.loads(json.dumps(provenance))
    contract['config']['evaluation'].pop('device')
    contract['environment'].pop('device')
    return contract


def _distribution(values: List[float]) -> DistributionSummary:
    return {'values': values, 'mean': statistics.mean(values), 'std': statistics.stdev(values), 'min': min(values), 'max': max(values)}


def _tensors(value: Dict[str, Any]) -> Dict[str, Tensor]:
    result = {'boxes': torch.tensor(value['boxes'], dtype=torch.float32).reshape(-1, 7), 'labels': torch.tensor(value['labels'], dtype=torch.long)}
    if 'scores' in value:
        result['scores'] = torch.tensor(value['scores'], dtype=torch.float32)

    return result


def _verify_sweep(
    root: Path,
    reference_contract: Optional[Dict[str, Any]] = None,
    reference_rows: Optional[List[Dict[str, Any]]] = None
) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    manifest = _read_json(root / 'manifest.json')
    if manifest['status'] != 'complete':
        raise ValueError("All sweep repeats must be complete.")

    provenance = manifest['provenance']
    contract = _contract(provenance)
    if reference_contract is not None and contract != reference_contract:
        raise ValueError("Repeat settings, checkpoint, preprocessing, or environment differ.")

    reference_contract = contract
    if artifact_sha256(root / 'history_sources.json') != manifest['history_sources_sha256']:
        raise ValueError("Clean history provenance hash mismatch.")

    original = _read_json(Path(provenance['config']['evaluation']['output_dir']) / root.name / 'metrics.json')
    variants = {}
    for name, attack in provenance['config']['variants'].items():
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError("Variant must be one directory name.")

        path = root / name / 'records.json'
        if artifact_sha256(path) != manifest['records_sha256'][name]:
            raise ValueError("Sweep record hash mismatch.")

        rows = _read_json(path)
        tokens = [row['sample_token'] for row in rows]
        expected_count = len(provenance['config']['scenes']) * len(provenance['config']['frame_indices'])
        if len(rows) != expected_count or len(set(tokens)) != len(tokens):
            raise ValueError("Sweep must contain every unique selected frame.")
        if reference_rows is None:
            reference_rows = rows

        metrics = {arm: NuScenesDetectionMetrics() for arm in ('clean', 'random_noise', 'pgd')}
        for row, reference in zip(rows, reference_rows):
            if not row.get('serialization_verified') or row['linf'] > attack['epsilon'] + 1e-7:
                raise ValueError("Sweep replay or perturbation-budget verification failed.")

            for key in ('sample_token', 'seed', 'warmup_tokens', 'observation_sha256', 'source_image_sha256', 'targets'):
                if row[key] != reference[key]:
                    raise ValueError("Repeat sample order, seed, source, history, or targets differ.")

            for arm in ('clean', 'random_noise'):
                if row['predictions'][arm] != reference['predictions'][arm]:
                    raise ValueError("Matched clean/noise predictions differ across repeat settings.")

            delta = (root / name / row['delta_path']).resolve()
            if not delta.is_relative_to((root / name).resolve()) or artifact_sha256(delta) != row['delta_sha256']:
                raise ValueError("Invalid perturbation path or hash.")

            for arm, metric in metrics.items():
                metric.update([row['sample_token']], [_tensors(row['predictions'][arm])], [_tensors(row['targets'])])

        arms = {arm: json.loads(json.dumps(metric.compute())) for arm, metric in metrics.items()}
        if arms != original['variants'][name]['arms']:
            raise ValueError("Recomputed repeat metrics differ from generation.")

        before_half = [max(point['objective'] for point in row['trace'] if point['iteration'] <= attack['iterations'] // 2) for row in rows]
        before_quarter = [max(point['objective'] for point in row['trace'] if point['iteration'] <= 3 * attack['iterations'] // 4) for row in rows]
        best = [row['best_objective'] for row in rows]
        variants[name] = {
            'arms': arms,
            'runtime_seconds': sum(row['runtime_seconds'] for row in rows),
            'mean_best_objective': statistics.mean(best),
            'mean_objective_gain_second_half': statistics.mean(last - first for first, last in zip(before_half, best)),
            'mean_objective_gain_final_quarter': statistics.mean(last - first for first, last in zip(before_quarter, best)),
            'selected_iterations': [row['selected_iteration'] for row in rows],
            'selected_restarts': [row['selected_restart'] for row in rows],
            'improved_samples': sum(row['attack_status'] == 'improved' for row in rows)
        }

    return contract, reference_rows, {'root': str(root), 'device': provenance['environment']['device'], 'variants': variants}


def report_pgd_repeats(roots: Sequence[Path], destination: Path, baseline: str = 'baseline_20') -> Path:
    """
    Verify paired sweep repeats and summarize regeneration variability.

    Parameters
    ----------
    roots : Sequence[Path]
        Distinct completed sweep artifact directories. Settings and environment
        must match except for the execution device index.
    destination : Path
        Output JSON path; a sibling CSV contains the compact comparison table.
    baseline : str
        Variant used for paired per-repeat mAP differences.

    Returns
    -------
    Path
        Report with recomputed metrics, sample standard deviations, paired
        differences, and within-trajectory objective gains. Repeat variability
        is conditional on the selected frames and is not a dataset confidence
        interval. GPU indices may differ but GPU models must match.
    """
    if len(roots) < 2 or len({root.resolve() for root in roots}) != len(roots):
        raise ValueError("Repeat reporting requires at least two distinct runs.")

    reference_contract = None
    reference_rows = None
    repeats = []
    for root in roots:
        reference_contract, reference_rows, verified = _verify_sweep(root, reference_contract, reference_rows)
        repeats.append(verified)

    names = reference_contract['config']['variants']
    if baseline not in names:
        raise ValueError("Baseline variant is absent from the repeats.")

    summary = {}
    for name in names:
        values = [repeat['variants'][name] for repeat in repeats]
        summary[name] = {
            'attack': names[name],
            'pgd_mAP': _distribution([value['arms']['pgd']['mAP'] for value in values]),
            'paired_mAP_difference_from_baseline': _distribution(
                [repeat['variants'][name]['arms']['pgd']['mAP'] - repeat['variants'][baseline]['arms']['pgd']['mAP'] for repeat in repeats]
            ),
            'runtime_seconds': _distribution([value['runtime_seconds'] for value in values]),
            'mean_best_objective': _distribution([value['mean_best_objective'] for value in values]),
            'mean_objective_gain_final_quarter': _distribution([value['mean_objective_gain_final_quarter'] for value in values])
        }

    report = {
        'status': 'complete',
        'contract': reference_contract,
        'num_repeats': len(repeats),
        'num_samples_per_variant': len(reference_rows),
        'hashes_and_metrics_verified': True,
        'baseline': baseline,
        'summary': summary,
        'repeats': repeats,
        'notes': (
            "Fixed-seed regeneration repeats on identical development frames. "
            "Standard deviations describe these repeats, not dataset uncertainty. "
            "Device indices may differ; saved configuration and GPU model match. "
            "Lower mAP means stronger degradation. Objective convergence and mAP stability are different criteria."
        )
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(destination)
    with destination.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'variant', 'mAP_mean', 'mAP_std', 'mAP_min',
            'mAP_max', 'paired_difference_mean', 'runtime_mean_seconds',
            'final_quarter_objective_gain_mean'
        ])
        for name, value in summary.items():
            metric = value['pgd_mAP']
            writer.writerow([
                name,
                metric['mean'],
                metric['std'],
                metric['min'],
                metric['max'],
                value['paired_mAP_difference_from_baseline']['mean'],
                value['runtime_seconds']['mean'],
                value['mean_objective_gain_final_quarter']['mean']
            ])

    return destination


def freeze_pgd_evaluation(sweep_root: Path, destination: Path, tolerance: float = 0.005) -> Path:
    """
    Audit broader development evidence and freeze a primary evaluation config.

    Parameters
    ----------
    sweep_root : Path
        Completed sweep covering every frozen development scene. Variants must
        share the classification objective, camera support, budget, and seed.
    destination : Path
        New directory for immutable decision metadata and evaluation YAML.
    tolerance : float
        Maximum mAP difference from the strongest variant when choosing the
        fastest qualifying setting. Must be declared before running the sweep.

    Returns
    -------
    Path
        Frozen evaluation YAML. Incomplete evidence, changed artifacts, or a
        selected attack failing to beat both clean and noise controls raises.
        This practical rule does not prove optimization convergence.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Selection tolerance must be finite and nonnegative.")
    if destination.exists():
        raise FileExistsError("Frozen settings already exist; never overwrite an evaluation decision.")

    contract, rows, verified = _verify_sweep(sweep_root)
    manifest = _read_json(sweep_root / 'manifest.json')
    evaluation = manifest['provenance']['config']['evaluation']
    partition = _read_json(Path(evaluation['manifest_path']))
    source = _read_json(Path(evaluation['source_path']))
    if source['checkpoint_sha256'] != contract['checkpoint_sha256'] or source['contract_sha256'] != contract['contract_sha256']:
        raise ValueError("Frozen model source differs from development evidence.")

    development = {scene['name'] for scene in partition['development_scenes']}
    if set(contract['config']['scenes']) != development:
        raise ValueError("Freezing requires evidence from every development scene.")
    if contract['checkpoint_sha256'] != partition['checkpoint_sha256'] or contract['contract_sha256'] != partition['contract_sha256']:
        raise ValueError("Development partition and sweep checkpoint differ.")

    variants = contract['config']['variants']
    if any(tuple(attack['cameras']) != ('CAM_FRONT',) for attack in variants.values()):
        raise ValueError("This freeze workflow is scoped to the primary front-camera attack.")

    fixed = [{key: value for key, value in attack.items() if key in ('cameras', 'epsilon', 'seed', 'objective')} for attack in variants.values()]
    if any(item != fixed[0] for item in fixed) or any(attack.get('objective', 'classification') != 'classification' for attack in variants.values()):
        raise ValueError("Freeze one classification threat model at a time.")

    summaries = verified['variants']
    strongest = min(value['arms']['pgd']['mAP'] for value in summaries.values())
    eligible = [name for name, value in summaries.items() if value['arms']['pgd']['mAP'] <= strongest + tolerance]
    selected = min(eligible, key=lambda name: (summaries[name]['runtime_seconds'], name))
    arms = summaries[selected]['arms']
    if arms['pgd']['mAP'] >= min(arms['clean']['mAP'], arms['random_noise']['mAP']):
        raise ValueError("Selected PGD must outperform both clean and random-noise controls before evaluation.")

    config = PGDCorpusConfig(
        evaluation=RobustnessEvaluationConfig(**{**evaluation, 'subset': 'evaluation'}),
        attack=PGDConfig(**variants[selected]),
        protocol='isolated',
        artifact_dir=contract['config']['artifact_dir']
    )
    payload = {
        'evaluation': asdict(config.evaluation),
        'attack': asdict(config.attack),
        'generation': {key: value for key, value in asdict(config).items() if key not in ('evaluation', 'attack')}
    }
    decision = {
        'status': 'frozen',
        'rule': "Fastest measured setting within the declared mAP tolerance of the strongest development setting; must beat clean and bounded-noise controls.",
        'tolerance_mAP': tolerance,
        'selected_variant': selected,
        'eligible_variants': eligible,
        'development_scenes': len(development),
        'development_frames': len(rows),
        'evidence': str(sweep_root),
        'evidence_manifest_sha256': artifact_sha256(sweep_root / 'manifest.json'),
        'partition_sha256': artifact_sha256(Path(evaluation['manifest_path'])),
        'source_sha256': artifact_sha256(Path(evaluation['source_path'])),
        'checkpoint_sha256': contract['checkpoint_sha256'],
        'contract_sha256': contract['contract_sha256'],
        'variants': summaries,
        'convergence_proven': False,
        'scope': (
            "Primary front-camera classification PGD with isolated clean history. "
            "No selection uses evaluation outcomes. "
            "Localization, other camera masks, and temporal protocols are separate experiments."
        )
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=destination.name + '-', dir=destination.parent))
    try:
        config_path = temporary / 'evaluation.yaml'
        config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding='utf-8')
        decision['evaluation_config_sha256'] = artifact_sha256(config_path)
        (temporary / 'decision.json').write_text(json.dumps(decision, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise

    return destination / 'evaluation.yaml'
