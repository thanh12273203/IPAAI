import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def _write_csv(path: Path, rows: List[Dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_flowpure_report(comparison_path: Path, output_dir: Path) -> Path:
    """
    Export verified continuous evaluation statistics and reference figures.

    Parameters
    ----------
    comparison_path : Path
        Four-sigma comparison JSON linking three-seed summaries and reports.
    output_dir : Path
        Destination for JSON, CSV, PNG and SVG artifacts.

    Returns
    -------
    Path
        Machine-readable statistics with source hashes and plotting semantics.
    """
    comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
    if comparison['status'] != 'complete':
        raise ValueError("The comparison must be complete.")

    records, classes, sources = [], [], []
    reference = None
    for row in comparison['rows']:
        summary_path = Path(row['summary'])
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if sorted(summary['seeds']) != [42, 43, 44] or len(summary['reports']) != 3 or len(summary['report_sha256']) != 3:
            raise ValueError("Expected seeds 42, 43 and 44.")

        for filename, expected_hash in zip(summary['reports'], summary['report_sha256']):
            path = Path(filename)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            report = json.loads(path.read_text(encoding='utf-8'))
            if (
                digest != expected_hash
                or report['status'] != 'complete'
                or not report['saved_predictions_verified']
                or not report['saved_metrics_match_exactly']
                or report['num_samples'] != 4814
                or report['protocol'] != 'continuous'
                or report['flow_settings'] != {'sigma': row['sigma'], 'sigma_max': 0.3, 'steps': 10}
            ):
                raise ValueError(f"Invalid or incompatible report: {path}")

            identity = {
                'sample_tokens': report['sample_tokens'],
                'corpus_name': report['corpus_name'],
                **{key: report['provenance'][key] for key in (
                    'detector_checkpoint_sha256', 'purifier_checkpoint_sha256',
                    'detector_contract_sha256', 'records_sha256', 'manifest_sha256'
                )},
                'references': {arm: report['arms'][arm] for arm in ('clean', 'pgd', 'random_noise')}
            }
            if reference is not None and identity != reference:
                raise ValueError("Comparison populations, checkpoints or reference metrics differ.")

            reference = identity
            sources.append({'path': filename, 'sha256': digest})
            for arm, metrics in report['arms'].items():
                records.append({
                    'sigma': row['sigma'],
                    'seed': report['seed'],
                    'arm': arm,
                    **{key: metrics[key] for key in ('mAP', 'mATE', 'mASE', 'mAOE')},
                    'clean_cost_relative': report['paired']['clean_cost_relative'],
                    'lost_map_recovery': report['paired']['recovery_fraction'],
                    'purification_seconds_per_keyframe': report['purification_seconds_per_keyframe'].get(arm, 0),
                    'detector_seconds_per_keyframe': report['detector_seconds_per_keyframe'][arm]
                })
                for name, values in metrics['per_class'].items():
                    classes.append({
                        'sigma': row['sigma'],
                        'seed': report['seed'],
                        'arm': arm,
                        'class': name,
                        **{key: values[key] for key in ('AP', 'mATE', 'mASE', 'mAOE')}
                    })

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / 'replicates.csv', records)
    _write_csv(output_dir / 'per_class.csv', classes)
    _write_csv(output_dir / 'summary.csv', comparison['rows'])
    aggregates = []
    for row in comparison['rows']:
        for arm in reference['references'].keys() | {'sanitized_clean', 'sanitized_pgd'}:
            for metric in ('mAP', 'mATE', 'mASE', 'mAOE'):
                values = [r[metric] for r in records if r['sigma'] == row['sigma'] and r['arm'] == arm]
                aggregates.append({
                    'sigma': row['sigma'],
                    'arm': arm,
                    'metric': metric,
                    'mean': statistics.mean(values),
                    'std_ddof0': statistics.pstdev(values),
                    'seed_count': len(values)
                })

    aggregates.sort(key=lambda row: (row['sigma'], row['arm'], row['metric']))
    _write_csv(output_dir / 'aggregate_metrics.csv', aggregates)
    payload = {
        'schema': 'flowpure_reference_figures_v1',
        'scope': '120 scenes, 4814 unique frames, three purifier seeds; continuous non-adaptive evaluation.',
        'units': {
            'mAP': 'fraction',
            'AP': 'fraction',
            'mATE': 'metres',
            'mASE': 'unitless',
            'mAOE': 'radians',
            'sigma': 'RGB standard deviation'
        },
        'formulas': {
            'clean_cost_relative': '(clean_mAP - sanitized_clean_mAP) / clean_mAP',
            'lost_map_recovery': '(sanitized_pgd_mAP - pgd_mAP) / (clean_mAP - pgd_mAP)'
        },
        'uncertainty': 'Population standard deviation across three purifier seeds (ddof=0), not scene uncertainty or confidence intervals.',
        'selection': 'Sigma 0.05 is selected for final result generation and presentation; 0.025, 0.1 and 0.2 are ablations. This reporting choice follows the completed comparison, not selection before evaluation.',
        'comparison_source': {'path': str(comparison_path), 'sha256': hashlib.sha256(comparison_path.read_bytes()).hexdigest()},
        'sources': sources,
        'identity': reference,
        'summary': comparison['rows'],
        'aggregate_metrics': aggregates,
        'replicates': records,
        'per_class': classes
    }
    destination = output_dir / 'statistics.json'
    destination.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    sigmas = [row['sigma'] for row in comparison['rows']]
    colors = {'sanitized_clean': '#2378a5', 'sanitized_pgd': '#d66a21'}
    labels = {'sanitized_clean': "Purified clean", 'sanitized_pgd': "Purified PGD"}
    figures = {}
    figure, axis = plt.subplots(figsize=(7, 4))
    for arm in colors:
        values = [[r['mAP'] for r in records if r['sigma'] == sigma and r['arm'] == arm] for sigma in sigmas]
        axis.errorbar(
            sigmas,
            [statistics.mean(v) for v in values],
            yerr=[statistics.pstdev(v) for v in values],
            marker='o',
            capsize=4,
            label=labels[arm],
            color=colors[arm]
        )
        for sigma, draws in zip(sigmas, values):
            axis.scatter([sigma] * 3, draws, color=colors[arm], s=12, alpha=0.5)

    for arm, label, color in (('clean', "Clean baseline", '#444444'), ('pgd', "PGD baseline", '#999999')):
        axis.axhline(reference['references'][arm]['mAP'], color=color, linestyle='--', label=label)

    axis.set(xlabel="Inference Gaussian sigma", ylabel="Diagnostic mAP", ylim=(0, 0.32), xticks=sigmas)
    axis.legend()
    figures['map_vs_sigma'] = figure
    figure, axis = plt.subplots(figsize=(6, 4))
    for row in comparison['rows']:
        draws = [r for r in records if r['sigma'] == row['sigma'] and r['arm'] == 'sanitized_pgd']
        axis.scatter(
            [100 * r['clean_cost_relative'] for r in draws],
            [100 * r['lost_map_recovery'] for r in draws],
            alpha=0.35,
            color='#2378a5'
        )
        x, y = 100 * row['relative_clean_cost'], 100 * row['lost_map_recovery']
        axis.scatter(x, y, color='#2378a5')
        axis.annotate(f"sigma {row['sigma']:g}", (x, y), xytext=(5, 6), textcoords='offset points')

    axis.axvline(5, color='gray', linestyle='--', label="Development clean-cost criterion")
    axis.axhline(50, color='gray', linestyle=':')
    axis.set(xlabel="Relative clean mAP cost (%)", ylabel="Lost-mAP recovery (%)", xlim=(0, 36), ylim=(40, 95))
    figures['cost_vs_recovery'] = figure
    names = list(reference['references']['clean']['per_class'])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for axis, arm, baseline, title in zip(axes, colors, ('clean', 'pgd'), ("Purified clean minus clean", "Purified PGD minus PGD")):
        matrix = []
        for name in names:
            differences = []
            baseline_ap = reference['references'][baseline]['per_class'][name]['AP']
            for sigma in sigmas:
                draws = [
                    r['AP'] for r in classes
                    if r['sigma'] == sigma and r['arm'] == arm and r['class'] == name
                ]
                differences.append(100 * (statistics.mean(draws) - baseline_ap))

            matrix.append(differences)

        matrix = np.asarray(matrix)
        extent = max(float(np.abs(matrix).max()), 0.01)
        heatmap = axis.imshow(matrix, cmap='RdBu', vmin=-extent, vmax=extent, aspect='auto')
        axis.set(
            xticks=range(len(sigmas)),
            xticklabels=[str(s) for s in sigmas],
            yticks=range(len(names)),
            yticklabels=names,
            xlabel="Inference sigma",
            title=title
        )
        figure.colorbar(heatmap, ax=axis, label="AP difference (percentage points)")

    figures['per_class_changes'] = figure
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for axis, metric, unit in zip(axes, ('mATE', 'mASE', 'mAOE'), ('metres', 'unitless', 'radians')):
        for arm in colors:
            values = [[r[metric] for r in records if r['sigma'] == sigma and r['arm'] == arm] for sigma in sigmas]
            axis.errorbar(
                sigmas,
                [statistics.mean(v) for v in values],
                yerr=[statistics.pstdev(v) for v in values],
                marker='o',
                capsize=3,
                label=labels[arm],
                color=colors[arm]
            )

        for arm, color in (('clean', '#444444'), ('pgd', '#999999')):
            axis.axhline(reference['references'][arm][metric], color=color, linestyle='--', label=arm)

        axis.set(xlabel="Inference sigma", ylabel=f"{metric} ({unit})", xticks=sigmas)

    axes[0].legend(fontsize=8)
    figures['localization_errors'] = figure
    for name, figure in figures.items():
        if name in ('map_vs_sigma', 'cost_vs_recovery'):
            figure.tight_layout()

        figure.savefig(output_dir / f'{name}.png', dpi=300)
        figure.savefig(output_dir / f'{name}.svg')
        plt.close(figure)

    return destination
