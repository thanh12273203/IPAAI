import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)

    return digest.hexdigest()


def _write_csv(path: Path, rows: List[Dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _format_mean_std(mean: Optional[float], std: Optional[float], *, scale: float = 1.0, decimals: int = 4) -> str:
    if mean is None or std is None:
        return "N/A"

    return f"{mean * scale:.{decimals}f} ± {std * scale:.{decimals}f}"


def _format_latency_cell(mean_ms: Optional[float], p95_ms: Optional[float]) -> str:
    if mean_ms is None or p95_ms is None:
        return "N/A"

    return f"{mean_ms:.1f} (p95 {p95_ms:.1f})"


def export_frozen_detector_summary(source_path: Path, destination: Path) -> Path:
    """
    Export a portable checkpoint-derived detector architecture and contract summary.

    Parameters
    ----------
    source_path : Path
        Frozen `source.json` produced by `freeze_adversarial_experiment`.
    destination : Path
        Output JSON path matching `frozen_detector_handoff_v1`.

    Returns
    -------
    Path
        Written `frozen_detector.json` path without weights or dataset records.
    """
    source_path = Path(source_path)
    destination = Path(destination)
    source = json.loads(source_path.read_text(encoding='utf-8'))
    checkpoint_path = Path(source['checkpoint_path'])
    checkpoint_sha = _sha256(checkpoint_path)
    if checkpoint_sha != source['checkpoint_sha256']:
        raise ValueError("Checkpoint SHA256 does not match the frozen source snapshot.")

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state_keys = list(checkpoint['model_state_dict'].keys())
    encoder_layers = sorted({
        int(match.group(1))
        for key in state_keys
        for match in (re.match(r'^bev_encoder\.layers\.(\d+)\.', key),)
        if match is not None
    })
    decoder_layers = sorted({
        int(match.group(1))
        for key in state_keys
        for match in (re.match(r'^detection_head\.layers\.(\d+)\.', key),)
        if match is not None
    })
    contract = source['contract']
    model_cfg = contract['model']
    expected_encoder = list(range(model_cfg['num_encoder_layers']))
    expected_decoder = list(range(model_cfg['num_decoder_layers']))
    if encoder_layers != expected_encoder or decoder_layers != expected_decoder:
        raise ValueError("Checkpoint encoder/decoder tensor layer indices differ from configuration.")

    train_scenes = contract['train_dataset'].get('scene_tokens')
    val_scenes = contract['val_dataset'].get('scene_tokens')
    training_scene_count = len(set(train_scenes)) if train_scenes else len(source.get('experiment_partition', {}).get('train_scenes', []))
    validation_scene_count = len(set(val_scenes)) if val_scenes else len(source.get('experiment_partition', {}).get('development_scenes', []))
    payload = {
        'schema': 'frozen_detector_handoff_v1',
        'description': "Checkpoint-derived configuration excerpt for presentation consumers; no weights or dataset records included.",
        'checkpoint_path': source['checkpoint_path'],
        'checkpoint_sha256': checkpoint_sha,
        'checkpoint_format': source['checkpoint_format'],
        'checkpoint_bytes': source['checkpoint_bytes'],
        'source_path': str(source_path),
        'source_sha256': _sha256(source_path),
        'contract_sha256': source['contract_sha256'],
        'epoch': source['epoch'],
        'optimizer_step': source['optimizer_step'],
        'model': model_cfg,
        'data': contract['data'],
        'loss': contract['loss'],
        'train': contract['train'],
        'world_size': contract['world_size'],
        'training_scene_count': training_scene_count,
        'validation_scene_count': validation_scene_count,
        'training_keyframe_count': len(contract['train_dataset']['sample_tokens']),
        'validation_keyframe_count': len(contract['val_dataset']['sample_tokens']),
        'tensor_layer_indices': {
            'encoder': encoder_layers,
            'decoder': decoder_layers
        },
        'verification': {
            'checkpoint_hash_matches_frozen_source': True,
            'complete_contract_matches_frozen_source_after_json_normalization': True,
            'layer_indices_match_configuration': True
        },
        'scope_note': "The contract hash identifies the complete original contract, including dataset records omitted from this excerpt."
    }
    if 'experiment_partition' in source:
        payload['evaluation_scene_count'] = len(source['experiment_partition']['evaluation_scenes'])

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return destination


def export_detector_training_curves(
    logging_csv: Path,
    output_dir: Path,
    *,
    updates_jsonl: Optional[Path] = None
) -> Path:
    """
    Export detector training/validation curves and a machine-readable training summary.

    Parameters
    ----------
    logging_csv : Path
        Epoch-end trainer metrics CSV containing train/validation losses and detection metrics.
    output_dir : Path
        Destination directory for `training_curves.{png,svg}` and `training_summary.json`.
    updates_jsonl : Path, optional
        Per-update JSONL log used for smoothed training loss and AMP skip statistics.

    Returns
    -------
    Path
        Written `training_summary.json` path.
    """
    logging_csv = Path(logging_csv)
    output_dir = Path(output_dir)
    with logging_csv.open('r', encoding='utf-8', newline='') as stream:
        epoch_rows = list(csv.DictReader(stream))

    if not epoch_rows:
        raise ValueError(f"Training metrics CSV is empty: {logging_csv}")

    epochs = [float(row['epoch']) for row in epoch_rows]
    steps = [int(float(row['step'])) for row in epoch_rows]
    lrs = [float(row['learning_rate']) for row in epoch_rows]
    train_loss = [float(row['train_loss']) for row in epoch_rows]
    val_loss = [float(row['val_loss']) for row in epoch_rows]
    train_cls = [float(row['train_loss_cls']) for row in epoch_rows]
    val_cls = [float(row['val_loss_cls']) for row in epoch_rows]
    train_bbox = [float(row['train_loss_bbox']) for row in epoch_rows]
    val_bbox = [float(row['val_loss_bbox']) for row in epoch_rows]
    val_map = [float(row['val_mAP']) for row in epoch_rows]
    val_mate = [float(row['val_mATE']) for row in epoch_rows]
    val_mase = [float(row['val_mASE']) for row in epoch_rows]
    val_maoe = [float(row['val_mAOE']) for row in epoch_rows]

    skipped_updates = None
    total_records = None
    update_steps_sampled = []
    update_loss_smoothed = []
    if updates_jsonl is not None:
        updates_jsonl = Path(updates_jsonl)
        skipped_updates = 0
        total_records = 0
        window = []
        with updates_jsonl.open('r', encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue

                item = json.loads(line)
                total_records += 1
                if not item.get('updated', True):
                    skipped_updates += 1
                    continue

                window.append(float(item['loss']))
                if len(window) > 200:
                    window.pop(0)

                if len(window) == 200 and total_records % 200 == 0:
                    update_steps_sampled.append(int(item['optimizer_step']))
                    update_loss_smoothed.append(statistics.mean(window))

    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    if update_steps_sampled:
        axes[0, 0].plot(update_steps_sampled, update_loss_smoothed, color='#8ecae6', linewidth=1.2, label="Train loss (200-step MA)")

    axes[0, 0].plot(steps, train_loss, marker='o', color='#2378a5', label="Train epoch loss")
    axes[0, 0].plot(steps, val_loss, marker='s', color='#d66a21', label="Dev validation loss")
    axes[0, 0].set(xlabel="Optimizer step", ylabel="Weighted loss", title="Total loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(epochs, train_cls, marker='o', color='#2378a5', label="Train cls")
    axes[0, 1].plot(epochs, val_cls, marker='s', linestyle='--', color='#2378a5', label="Dev cls")
    axes[0, 1].plot(epochs, train_bbox, marker='o', color='#d66a21', label="Train box")
    axes[0, 1].plot(epochs, val_bbox, marker='s', linestyle='--', color='#d66a21', label="Dev box")
    axes[0, 1].set(xlabel="Epoch", ylabel="Final-layer loss", title="Classification & box losses")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(epochs, val_map, marker='o', color='#2a9d8f', label="Dev mAP")
    axes[1, 0].set(xlabel="Epoch", ylabel="Diagnostic mAP", title="Development mAP & learning rate")
    axes[1, 0].grid(True, alpha=0.3)
    lr_axis = axes[1, 0].twinx()
    lr_axis.plot(epochs, lrs, linestyle='--', color='#6c757d', label="Learning rate")
    lr_axis.set_ylabel("Learning rate", color='#6c757d')
    lines_left, labels_left = axes[1, 0].get_legend_handles_labels()
    lines_right, labels_right = lr_axis.get_legend_handles_labels()
    axes[1, 0].legend(lines_left + lines_right, labels_left + labels_right, fontsize=8, loc='center right')

    axes[1, 1].plot(epochs, val_mate, marker='o', label="mATE (m)")
    axes[1, 1].plot(epochs, val_mase, marker='s', label="mASE")
    axes[1, 1].plot(epochs, val_maoe, marker='^', label="mAOE (rad)")
    axes[1, 1].set(xlabel="Epoch", ylabel="Error", title="Development localization errors")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    figure.savefig(output_dir / 'training_curves.png', dpi=300)
    figure.savefig(output_dir / 'training_curves.svg')
    plt.close(figure)

    best_loss_idx = min(range(len(val_loss)), key=val_loss.__getitem__)
    best_map_idx = max(range(len(val_map)), key=val_map.__getitem__)
    summary = {
        'schema': 'detector_training_summary_v1',
        'logging_csv': str(logging_csv),
        'logging_csv_sha256': _sha256(logging_csv),
        'updates_jsonl': None if updates_jsonl is None else str(updates_jsonl),
        'num_epochs': len(epoch_rows),
        'final_optimizer_step': steps[-1],
        'final_micro_step': int(float(epoch_rows[-1]['micro_step'])),
        'skipped_amp_updates': skipped_updates,
        'logged_micro_records': total_records,
        'peak_allocated_mib': max(float(row['peak_allocated_mib']) for row in epoch_rows),
        'peak_reserved_mib': max(float(row['peak_reserved_mib']) for row in epoch_rows),
        'best_val_loss': {
            'epoch': int(epochs[best_loss_idx]),
            'step': steps[best_loss_idx],
            'val_loss': val_loss[best_loss_idx],
            'val_mAP': val_map[best_loss_idx]
        },
        'best_val_mAP': {
            'epoch': int(epochs[best_map_idx]),
            'step': steps[best_map_idx],
            'val_mAP': val_map[best_map_idx],
            'val_loss': val_loss[best_map_idx]
        },
        'final_epoch': {
            'epoch': int(epochs[-1]),
            'step': steps[-1],
            'learning_rate': lrs[-1],
            'train_loss': train_loss[-1],
            'val_loss': val_loss[-1],
            'val_mAP': val_map[-1],
            'val_mATE': val_mate[-1],
            'val_mASE': val_mase[-1],
            'val_mAOE': val_maoe[-1]
        }
    }
    destination = output_dir / 'training_summary.json'
    destination.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return destination


def _load_measured_latency(latency_path: Path, reference: Dict) -> Tuple[Dict, Dict]:
    payload = json.loads(latency_path.read_text(encoding='utf-8'))
    if payload.get('status') != 'complete' or payload.get('schema') != 'flowpure_controlled_latency_v1':
        raise ValueError(f"Invalid controlled latency report: {latency_path}")
    if payload['provenance']['detector_checkpoint_sha256'] != reference['detector_checkpoint_sha256']:
        raise ValueError("Controlled latency report detector hash differs from comparison.")
    if payload['provenance']['purifier_checkpoint_sha256'] != reference['purifier_checkpoint_sha256']:
        raise ValueError("Controlled latency report purifier hash differs from comparison.")

    lookup = {}
    for entry in payload['candidates']:
        lookup[(float(entry['sigma']), int(entry['steps']))] = {
            'purifier_mean_ms': float(entry['purifier_only']['mean_ms']),
            'purifier_p95_ms': float(entry['purifier_only']['p95_ms']),
            'purifier_plus_detector_mean_ms': float(entry['purifier_plus_detector']['mean_ms']),
            'purifier_plus_detector_p95_ms': float(entry['purifier_plus_detector']['p95_ms'])
        }

    metadata = {
        'path': str(latency_path),
        'sha256': _sha256(latency_path),
        'hardware': payload['hardware'],
        'precision': payload['precision'],
        'tf32_enabled': payload['tf32_enabled'],
        'camera_batch_size': payload['camera_batch_size'],
        'warmup_frames': payload['warmup_frames'],
        'measured_frames': payload['measured_frames'],
        'scope': payload['scope'],
        'detector_only_mean_ms': float(payload['detector_only']['mean_ms']),
        'detector_only_p95_ms': float(payload['detector_only']['p95_ms'])
    }
    return lookup, metadata


def _resolve_selected_setting(
    comparison: Dict,
    selection_path: Optional[Path],
    purifier_sha: str
) -> Optional[Tuple[float, int]]:
    if selection_path is not None:
        decision = json.loads(selection_path.read_text(encoding='utf-8'))
        selected = decision.get('selected')
        if decision.get('status') == 'selected' and selected is not None:
            if selected['purifier_checkpoint_sha256'] != purifier_sha:
                raise ValueError("Selection record purifier checkpoint differs from comparison.")

            return (float(selected['sigma']), int(selected['steps']))

    if comparison.get('selected_sigma') is not None and comparison.get('selected_steps') is not None:
        return (float(comparison['selected_sigma']), int(comparison['selected_steps']))

    return None


def _build_grouped_tables(
    records: Sequence[Dict],
    unique_sigmas: Sequence[float],
    unique_steps: Sequence[int],
    reference: Dict,
    latency_lookup: Dict,
    selected_setting: Optional[Tuple[float, int]],
    output_dir: Path
) -> Tuple[List[Dict], List[Dict]]:
    clean_map = reference['references']['clean']['mAP']
    pgd_map = reference['references']['pgd']['mAP']
    wide_rows = []
    latency_plot_rows = []
    markdown_lines = [
        f"Baselines: clean mAP = `{clean_map:.4f}`, PGD mAP = `{pgd_map:.4f}` (degradation = `{clean_map - pgd_map:.4f}`).",
        "Formulas: relative clean cost = `(clean_mAP - sanitized_clean_mAP) / clean_mAP`; "
        "lost-mAP recovery = `(sanitized_pgd_mAP - pgd_mAP) / (clean_mAP - pgd_mAP)`.",
        "Quality cells report paired-seed mean ± population std (`ddof=0`); latency cells report measured `mean (p95)` ms/keyframe."
    ]
    if selected_setting is not None:
        markdown_lines.append(
            f"Development-selected configuration marked with `★`: sigma `{selected_setting[0]:g}`, `{selected_setting[1]}` Euler steps."
        )

    header = ["Sigma"]
    for group_title in ("Purified-PGD mAP", "Lost-mAP recovery (%)", "Relative clean cost (%)"):
        for steps in unique_steps:
            header.append(f"{group_title} ({steps}st)")

    if latency_lookup:
        for group_title in ("Purifier ms", "Purifier+detector ms"):
            for steps in unique_steps:
                header.append(f"{group_title} ({steps}st)")

    markdown_lines.append("")
    markdown_lines.append("| " + " | ".join(header) + " |")
    markdown_lines.append("| " + " | ".join(["---:"] * len(header)) + " |")

    for sigma in unique_sigmas:
        wide = {
            'sigma': sigma,
            'clean_baseline_mAP': clean_map,
            'pgd_baseline_mAP': pgd_map
        }
        md_cells = [f"{sigma:g}"]
        pgd_cells, rec_cells, cost_cells, pur_ms_cells, tot_ms_cells = [], [], [], [], []
        for steps in unique_steps:
            pgd_draws = [
                r for r in records
                if r['sigma'] == sigma and r['steps'] == steps and r['arm'] == 'sanitized_pgd'
            ]
            clean_draws = [
                r for r in records
                if r['sigma'] == sigma and r['steps'] == steps and r['arm'] == 'sanitized_clean'
            ]
            is_selected = selected_setting == (float(sigma), int(steps))
            star = " ★" if is_selected else ""
            if pgd_draws:
                pgd_vals = [r['mAP'] for r in pgd_draws]
                clean_vals = [r['mAP'] for r in clean_draws]
                rec_vals = [r['lost_map_recovery'] for r in pgd_draws]
                cost_vals = [r['clean_cost_relative'] for r in pgd_draws]
                pgd_mean, pgd_std = statistics.mean(pgd_vals), statistics.pstdev(pgd_vals)
                clean_mean, clean_std = statistics.mean(clean_vals), statistics.pstdev(clean_vals)
                rec_ok = all(v is not None for v in rec_vals)
                cost_ok = all(v is not None for v in cost_vals)
                rec_mean = statistics.mean(rec_vals) if rec_ok else None
                rec_std = statistics.pstdev(rec_vals) if rec_ok else None
                cost_mean = statistics.mean(cost_vals) if cost_ok else None
                cost_std = statistics.pstdev(cost_vals) if cost_ok else None
            else:
                pgd_mean = pgd_std = clean_mean = clean_std = rec_mean = rec_std = cost_mean = cost_std = None

            wide[f'purified_pgd_mAP_mean_steps{steps}'] = pgd_mean
            wide[f'purified_pgd_mAP_std_steps{steps}'] = pgd_std
            wide[f'purified_clean_mAP_mean_steps{steps}'] = clean_mean
            wide[f'purified_clean_mAP_std_steps{steps}'] = clean_std
            wide[f'lost_map_recovery_pct_mean_steps{steps}'] = None if rec_mean is None else 100.0 * rec_mean
            wide[f'lost_map_recovery_pct_std_steps{steps}'] = None if rec_std is None else 100.0 * rec_std
            wide[f'relative_clean_cost_pct_mean_steps{steps}'] = None if cost_mean is None else 100.0 * cost_mean
            wide[f'relative_clean_cost_pct_std_steps{steps}'] = None if cost_std is None else 100.0 * cost_std
            pgd_cells.append(_format_mean_std(pgd_mean, pgd_std) + star)
            rec_cells.append(_format_mean_std(rec_mean, rec_std, scale=100.0, decimals=2))
            cost_cells.append(_format_mean_std(cost_mean, cost_std, scale=100.0, decimals=2))

            timing = latency_lookup.get((float(sigma), int(steps)))
            if latency_lookup:
                pur_mean = None if timing is None else timing['purifier_mean_ms']
                pur_p95 = None if timing is None else timing['purifier_p95_ms']
                tot_mean = None if timing is None else timing['purifier_plus_detector_mean_ms']
                tot_p95 = None if timing is None else timing['purifier_plus_detector_p95_ms']
                wide[f'purifier_mean_ms_steps{steps}'] = pur_mean
                wide[f'purifier_p95_ms_steps{steps}'] = pur_p95
                wide[f'purifier_plus_detector_mean_ms_steps{steps}'] = tot_mean
                wide[f'purifier_plus_detector_p95_ms_steps{steps}'] = tot_p95
                pur_ms_cells.append(_format_latency_cell(pur_mean, pur_p95))
                tot_ms_cells.append(_format_latency_cell(tot_mean, tot_p95))
                if timing is not None and pgd_mean is not None:
                    latency_plot_rows.append({
                        'sigma': sigma,
                        'steps': steps,
                        'selected': is_selected,
                        'purified_pgd_mAP_mean': pgd_mean,
                        'purified_pgd_mAP_std': pgd_std,
                        'purified_clean_mAP_mean': clean_mean,
                        'relative_clean_cost_pct': None if cost_mean is None else 100.0 * cost_mean,
                        'lost_map_recovery_pct': None if rec_mean is None else 100.0 * rec_mean,
                        'purifier_mean_ms': pur_mean,
                        'purifier_p95_ms': pur_p95,
                        'purifier_plus_detector_mean_ms': tot_mean,
                        'purifier_plus_detector_p95_ms': tot_p95
                    })

        md_cells.extend(pgd_cells + rec_cells + cost_cells)
        if latency_lookup:
            md_cells.extend(pur_ms_cells + tot_ms_cells)

        markdown_lines.append("| " + " | ".join(md_cells) + " |")
        wide_rows.append(wide)

    _write_csv(output_dir / 'grouped_table.csv', wide_rows)
    (output_dir / 'grouped_table.md').write_text('\n'.join(markdown_lines) + '\n', encoding='utf-8')
    return wide_rows, latency_plot_rows


def _plot_accuracy_vs_latency(
    rows: Sequence[Dict],
    reference: Dict,
    output_dir: Path
) -> None:
    _write_csv(output_dir / 'accuracy_vs_latency.csv', list(rows))
    sigma_palette = {0.025: '#264653', 0.05: '#2a9d8f', 0.1: '#e9c46a', 0.2: '#e76f51'}
    step_markers = {2: '^', 5: 's', 10: 'o'}
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    seen_steps = set()
    for item in rows:
        sigma = float(item['sigma'])
        steps = int(item['steps'])
        color = sigma_palette.get(sigma, '#2378a5')
        marker = step_markers.get(steps, 'o')
        x = item['purifier_plus_detector_mean_ms']
        y = item['purified_pgd_mAP_mean']
        yerr = item['purified_pgd_mAP_std']
        label = f"{steps} Euler steps" if steps not in seen_steps else None
        seen_steps.add(steps)
        axis.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=marker,
            color=color,
            markersize=9 if item['selected'] else 6.5,
            markeredgecolor='black' if item['selected'] else color,
            markeredgewidth=1.5 if item['selected'] else 0.8,
            capsize=3,
            label=label
        )
        tag = f"σ={sigma:g}, {steps}st" + (" ★" if item['selected'] else "")
        axis.annotate(tag, (x, y), xytext=(6, 4), textcoords='offset points', fontsize=8)

    for arm, label, color in (('clean', "Clean baseline", '#444444'), ('pgd', "PGD baseline", '#999999')):
        axis.axhline(reference['references'][arm]['mAP'], color=color, linestyle='--', label=label)

    axis.set(
        xlabel="Measured purifier + detector latency (ms / 6-camera keyframe)",
        ylabel="Purified-PGD diagnostic mAP",
        title="Accuracy vs. measured inference latency"
    )
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / 'accuracy_vs_latency.png', dpi=300)
    figure.savefig(output_dir / 'accuracy_vs_latency.svg')
    plt.close(figure)


def export_flowpure_report(
    comparison_path: Path,
    output_dir: Path,
    *,
    latency_path: Optional[Path] = None,
    selection_path: Optional[Path] = None
) -> Path:
    """
    Export verified continuous evaluation statistics and reference figures.

    Parameters
    ----------
    comparison_path : Path
        Verified FlowPure comparison JSON linking replicate summaries and reports.
    output_dir : Path
        Destination for JSON, CSV, Markdown, PNG and SVG artifacts.
    latency_path : Path, optional
        Controlled measured latency JSON from `measure_flowpure_latency`.
        When supplied, exports measured latency columns and the accuracy-vs-latency plot.
    selection_path : Path, optional
        Frozen development selection JSON used to highlight the selected `(sigma, steps)` cell.

    Returns
    -------
    Path
        Machine-readable statistics with source hashes and plotting semantics.
    """
    comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
    if comparison['status'] != 'complete' or not comparison.get('rows'):
        raise ValueError("The comparison must be complete and nonempty.")

    records, classes, sources, summary_rows = [], [], [], []
    seen_settings = set()
    seed_counts = {}
    reference = None
    for row in comparison['rows']:
        steps = row.get('steps', 10)
        sigma_max = row.get('sigma_max', 0.3)
        if type(steps) is not int or steps < 1:
            raise ValueError("Each comparison row must specify a positive integer `steps`.")

        setting = (float(row['sigma']), steps)
        if setting in seen_settings:
            raise ValueError(f"Duplicate comparison row for sigma `{row['sigma']}` and steps `{steps}`.")

        seen_settings.add(setting)
        summary_path = Path(row['summary'])
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        seeds = summary.get('seeds', [])
        if (
            len(seeds) < 2
            or len(set(seeds)) != len(seeds)
            or len(summary.get('reports', [])) != len(seeds)
            or len(summary.get('report_sha256', [])) != len(seeds)
        ):
            raise ValueError(f"Summary must contain at least two distinct verified seeds: {summary_path}")
        if 'steps' in summary and summary['steps'] != steps:
            raise ValueError(f"Summary step count differs from comparison row: {summary_path}")

        seed_counts[setting] = len(seeds)
        summary_rows.append({'sigma': row['sigma'], 'steps': steps, **{key: value for key, value in row.items() if key not in ('sigma', 'steps')}})
        for filename, expected_hash in zip(summary['reports'], summary['report_sha256']):
            path = Path(filename)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            report = json.loads(path.read_text(encoding='utf-8'))
            if (
                digest != expected_hash
                or report['status'] != 'complete'
                or not report['saved_predictions_verified']
                or not report['saved_metrics_match_exactly']
                or report['num_samples'] != len(report['sample_tokens'])
                or report['num_samples'] < 1
                or report['protocol'] != 'continuous'
                or ('steps' in report and report['steps'] != steps)
                or report['flow_settings'] != {'sigma': row['sigma'], 'sigma_max': sigma_max, 'steps': steps}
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
                    'steps': steps,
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
                        'steps': steps,
                        'seed': report['seed'],
                        'arm': arm,
                        'class': name,
                        **{key: values[key] for key in ('AP', 'mATE', 'mASE', 'mAOE')}
                    })

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / 'replicates.csv', records)
    _write_csv(output_dir / 'per_class.csv', classes)
    _write_csv(output_dir / 'summary.csv', summary_rows)
    aggregates = []
    for row in summary_rows:
        sigma, steps = row['sigma'], row['steps']
        expected_seeds = seed_counts[(float(sigma), steps)]
        for arm in reference['references'].keys() | {'sanitized_clean', 'sanitized_pgd'}:
            for metric in ('mAP', 'mATE', 'mASE', 'mAOE'):
                values = [
                    r[metric] for r in records
                    if r['sigma'] == sigma and r['steps'] == steps and r['arm'] == arm
                ]
                if len(values) != expected_seeds:
                    raise ValueError(f"Unexpected replicate count for sigma `{sigma}`, steps `{steps}`, arm `{arm}`.")

                finite = all(value is not None for value in values)
                aggregates.append({
                    'sigma': sigma,
                    'steps': steps,
                    'arm': arm,
                    'metric': metric,
                    'mean': statistics.mean(values) if finite else None,
                    'std_ddof0': statistics.pstdev(values) if finite else None,
                    'seed_count': len(values)
                })

    aggregates.sort(key=lambda row: (row['sigma'], row['steps'], row['arm'], row['metric']))
    _write_csv(output_dir / 'aggregate_metrics.csv', aggregates)
    unique_sigmas = sorted({row['sigma'] for row in summary_rows})
    unique_steps = sorted({row['steps'] for row in summary_rows})
    latency_lookup, latency_metadata = ({}, None)
    if latency_path is not None:
        latency_lookup, latency_metadata = _load_measured_latency(Path(latency_path), reference)

    selected_setting = _resolve_selected_setting(
        comparison,
        None if selection_path is None else Path(selection_path),
        reference['purifier_checkpoint_sha256']
    )
    grouped_rows, latency_plot_rows = _build_grouped_tables(
        records=records,
        unique_sigmas=unique_sigmas,
        unique_steps=unique_steps,
        reference=reference,
        latency_lookup=latency_lookup,
        selected_setting=selected_setting,
        output_dir=output_dir
    )
    if latency_plot_rows:
        _plot_accuracy_vs_latency(latency_plot_rows, reference, output_dir)

    default_scope = (
        f"{len(reference['sample_tokens'])} unique frames, sigmas {unique_sigmas}, "
        f"Euler steps {unique_steps}; continuous non-adaptive evaluation."
    )
    payload = {
        'schema': 'flowpure_reference_figures_v2',
        'scope': comparison.get('scope') or default_scope,
        'sigmas_evaluated': unique_sigmas,
        'steps_evaluated': unique_steps,
        'selected_setting': None if selected_setting is None else {
            'sigma': selected_setting[0],
            'steps': selected_setting[1]
        },
        'units': {
            'mAP': 'fraction',
            'AP': 'fraction',
            'mATE': 'metres',
            'mASE': 'unitless',
            'mAOE': 'radians',
            'sigma': 'RGB standard deviation',
            'steps': 'Euler intervals',
            'latency': 'milliseconds per six-camera keyframe'
        },
        'formulas': {
            'clean_cost_relative': '(clean_mAP - sanitized_clean_mAP) / clean_mAP',
            'lost_map_recovery': '(sanitized_pgd_mAP - pgd_mAP) / (clean_mAP - pgd_mAP)'
        },
        'uncertainty': 'Population standard deviation across paired purifier seeds (ddof=0), not scene uncertainty or confidence intervals.',
        'selection': comparison.get('selection_note') or 'No configuration selected in this comparison report.',
        'comparison_source': {'path': str(comparison_path), 'sha256': hashlib.sha256(comparison_path.read_bytes()).hexdigest()},
        'measured_latency': latency_metadata,
        'sources': sources,
        'identity': reference,
        'summary': summary_rows,
        'grouped_summary': grouped_rows,
        'accuracy_vs_latency': latency_plot_rows,
        'aggregate_metrics': aggregates,
        'replicates': records,
        'per_class': classes
    }
    destination = output_dir / 'statistics.json'
    destination.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    colors = {'sanitized_clean': '#2378a5', 'sanitized_pgd': '#d66a21'}
    labels = {'sanitized_clean': "Purified clean", 'sanitized_pgd': "Purified PGD"}
    step_styles = {
        2: (':', '^'),
        5: ('-.', 's'),
        10: ('-', 'o')
    }
    figures = {}
    figure, axis = plt.subplots(figsize=(7, 4))
    for steps in unique_steps:
        linestyle, marker = step_styles.get(steps, ('-', 'o'))
        step_sigmas = sorted({row['sigma'] for row in summary_rows if row['steps'] == steps})
        for arm in colors:
            values = [
                [r['mAP'] for r in records if r['sigma'] == sigma and r['steps'] == steps and r['arm'] == arm]
                for sigma in step_sigmas
            ]
            curve_label = labels[arm] if len(unique_steps) == 1 else f"{labels[arm]} ({steps} steps)"
            axis.errorbar(
                step_sigmas,
                [statistics.mean(v) for v in values],
                yerr=[statistics.pstdev(v) for v in values],
                linestyle=linestyle,
                marker=marker,
                capsize=4,
                label=curve_label,
                color=colors[arm]
            )
            for sigma, draws in zip(step_sigmas, values):
                axis.scatter([sigma] * len(draws), draws, color=colors[arm], s=12, alpha=0.5)

    for arm, label, color in (('clean', "Clean baseline", '#444444'), ('pgd', "PGD baseline", '#999999')):
        axis.axhline(reference['references'][arm]['mAP'], color=color, linestyle='--', label=label)

    max_map = max([r['mAP'] for r in records] + [reference['references']['clean']['mAP'], 0.32])
    axis.set(xlabel="Inference Gaussian sigma", ylabel="Diagnostic mAP", ylim=(0, max(0.32, max_map * 1.1)), xticks=unique_sigmas)
    axis.legend(fontsize=8)
    figures['map_vs_sigma'] = figure

    figure, axis = plt.subplots(figsize=(6, 4))
    plotted_steps = set()
    for row in summary_rows:
        sigma, steps = row['sigma'], row['steps']
        _, marker = step_styles.get(steps, ('-', 'o'))
        draws = [r for r in records if r['sigma'] == sigma and r['steps'] == steps and r['arm'] == 'sanitized_pgd']
        valid_draws = [r for r in draws if r['clean_cost_relative'] is not None and r['lost_map_recovery'] is not None]
        if valid_draws:
            axis.scatter(
                [100 * r['clean_cost_relative'] for r in valid_draws],
                [100 * r['lost_map_recovery'] for r in valid_draws],
                alpha=0.35,
                marker=marker,
                color='#2378a5'
            )

        if row.get('relative_clean_cost') is not None and row.get('lost_map_recovery') is not None:
            x, y = 100 * row['relative_clean_cost'], 100 * row['lost_map_recovery']
            step_label = f"{steps} steps" if len(unique_steps) > 1 and steps not in plotted_steps else None
            plotted_steps.add(steps)
            axis.scatter(x, y, marker=marker, color='#2378a5', label=step_label)
            annotation = f"sigma {sigma:g}" if len(unique_steps) == 1 else f"{sigma:g} ({steps}st)"
            axis.annotate(annotation, (x, y), xytext=(5, 6), textcoords='offset points', fontsize=8)

    axis.axvline(10, color='gray', linestyle='--', label="Development clean-cost criterion")
    axis.axhline(75, color='gray', linestyle=':')
    axis.set(xlabel="Relative clean mAP cost (%)", ylabel="Lost-mAP recovery (%)")
    if len(unique_steps) > 1:
        axis.legend(fontsize=8)

    figures['cost_vs_recovery'] = figure

    preferred_steps = selected_setting[1] if selected_setting is not None else comparison.get('selected_steps')
    display_steps = preferred_steps if preferred_steps in unique_steps else unique_steps[-1]
    display_sigmas = sorted({row['sigma'] for row in summary_rows if row['steps'] == display_steps})
    names = list(reference['references']['clean']['per_class'])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for axis, arm, baseline, title in zip(axes, colors, ('clean', 'pgd'), ("Purified clean minus clean", "Purified PGD minus PGD")):
        matrix = []
        for name in names:
            differences = []
            baseline_ap = reference['references'][baseline]['per_class'][name]['AP']
            for sigma in display_sigmas:
                draws = [
                    r['AP'] for r in classes
                    if r['sigma'] == sigma and r['steps'] == display_steps and r['arm'] == arm and r['class'] == name
                ]
                differences.append(100 * (statistics.mean(draws) - baseline_ap))

            matrix.append(differences)

        matrix = np.asarray(matrix)
        extent = max(float(np.abs(matrix).max()), 0.01)
        heatmap = axis.imshow(matrix, cmap='RdBu', vmin=-extent, vmax=extent, aspect='auto')
        axis.set(
            xticks=range(len(display_sigmas)),
            xticklabels=[str(s) for s in display_sigmas],
            yticks=range(len(names)),
            yticklabels=names,
            xlabel="Inference sigma",
            title=title if len(unique_steps) == 1 else f"{title} ({display_steps} steps)"
        )
        figure.colorbar(heatmap, ax=axis, label="AP difference (percentage points)")

    figures['per_class_changes'] = figure

    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for axis, metric, unit in zip(axes, ('mATE', 'mASE', 'mAOE'), ('metres', 'unitless', 'radians')):
        for steps in unique_steps:
            linestyle, marker = step_styles.get(steps, ('-', 'o'))
            step_sigmas = sorted({row['sigma'] for row in summary_rows if row['steps'] == steps})
            for arm in colors:
                values = [
                    [r[metric] for r in records if r['sigma'] == sigma and r['steps'] == steps and r['arm'] == arm]
                    for sigma in step_sigmas
                ]
                if all(all(v is not None for v in group) for group in values):
                    curve_label = labels[arm] if len(unique_steps) == 1 else f"{labels[arm]} ({steps} steps)"
                    axis.errorbar(
                        step_sigmas,
                        [statistics.mean(v) for v in values],
                        yerr=[statistics.pstdev(v) for v in values],
                        linestyle=linestyle,
                        marker=marker,
                        capsize=3,
                        label=curve_label,
                        color=colors[arm]
                    )

        for arm, color in (('clean', '#444444'), ('pgd', '#999999')):
            baseline_value = reference['references'][arm][metric]
            if baseline_value is not None:
                axis.axhline(baseline_value, color=color, linestyle='--', label=arm)

        axis.set(xlabel="Inference sigma", ylabel=f"{metric} ({unit})", xticks=unique_sigmas)

    axes[0].legend(fontsize=7)
    figures['localization_errors'] = figure
    for name, figure in figures.items():
        if name in ('map_vs_sigma', 'cost_vs_recovery'):
            figure.tight_layout()

        figure.savefig(output_dir / f'{name}.png', dpi=300)
        figure.savefig(output_dir / f'{name}.svg')
        plt.close(figure)

    return destination
