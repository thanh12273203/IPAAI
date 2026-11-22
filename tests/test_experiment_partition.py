import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, NoReturn, Tuple

import pytest
from nuscenes.utils.splits import create_splits_scenes

import torch

from src.configs import DataConfig, ModelConfig, RobustnessEvaluationConfig
from src.engine import evaluate_clean_reference, freeze_adversarial_experiment, load_adversarial_experiment
from src.utils.data import (
    SceneSplitManifest,
    build_experiment_partition,
    experiment_scene_manifest,
    load_experiment_partition,
    save_experiment_manifests,
    validate_experiment_partition
)


@pytest.fixture
def partition_files(tmp_path: Path) -> Tuple[Path, Dict]:
    root = tmp_path / 'v1.0-trainval'
    root.mkdir()
    official = create_splits_scenes()
    scenes, samples = [], []
    for name in official['train'] + official['val']:
        token = f'{name}-sample'
        scenes.append({
            'name': name,
            'token': name,
            'first_sample_token': token,
            'last_sample_token': token,
            'nbr_samples': 1,
            'log_token': 'log',
            'description': "Daytime"
        })
        samples.append({'token': token, 'scene_token': name, 'prev': '', 'next': '', 'timestamp': 1})

    (root / 'scene.json').write_text(json.dumps(scenes))
    (root / 'sample.json').write_text(json.dumps(samples))
    (root / 'log.json').write_text(json.dumps([{'token': 'log', 'location': 'test-location'}]))
    partition = build_experiment_partition(tmp_path)
    path = tmp_path / 'partition.json'
    path.write_text(json.dumps(partition))
    return path, partition


def _refresh_digest(partition: Dict) -> None:
    content = {key: value for key, value in partition.items() if key != 'partition_sha256'}
    partition['partition_sha256'] = hashlib.sha256(
        json.dumps(content, sort_keys=True, allow_nan=False).encode('utf-8')
    ).hexdigest()


def _checkpoint(path: Path, partition: Dict) -> Path:
    manifest = experiment_scene_manifest(partition).to_dict()
    payload = {
        'format': 'bevformer_trainer_v1',
        'epoch': 16,
        'batch_offset': 0,
        'optimizer_step': 1,
        'run_name': 'fresh-test',
        'model_state_dict': {'weight': torch.tensor([1.])},
        'contract': {
            'model': asdict(ModelConfig()),
            'data': asdict(DataConfig(dataroot=str(path.parent))),
            **{
                key: {
                    'manifest': manifest,
                    'sample_tokens': [f'{scene["name"]}-sample' for scene in partition[f'{split}_scenes']]
                }
                for key, split in (('train_dataset', 'train'), ('val_dataset', 'development'))
            }
        }
    }
    torch.save(payload, path)
    return path


def test_partition_is_reproducible_and_detector_validation_excludes_evaluation(partition_files: Tuple) -> None:
    path, partition = partition_files
    state = random.getstate()
    assert build_experiment_partition(path.parent) == partition
    assert random.getstate() == state
    manifest = experiment_scene_manifest(partition)
    assert len(manifest.train_scenes) == 700
    assert len(manifest.validation_scenes) == 50
    assert partition['keyframe_counts'] == {'train': 700, 'development': 50, 'evaluation': 100}
    assert not {scene.token for scene in manifest.selected_scenes}.intersection(
        scene['token'] for scene in partition['evaluation_scenes']
    )
    assert load_experiment_partition(path, path.parent) == partition
    metadata = path.parent / 'v1.0-trainval/scene.json'
    metadata.write_text(metadata.read_text() + '\n')
    with pytest.raises(ValueError, match='metadata differs'):
        load_experiment_partition(path, path.parent)


@pytest.mark.parametrize('mutation', ['overlap', 'membership', 'seed', 'tokens', 'smoke', 'counts'])
def test_partition_rejects_corruption_even_with_recomputed_digest(partition_files: Tuple, mutation: str) -> None:
    _, partition = partition_files
    if mutation == 'overlap':
        partition['evaluation_scenes'][0] = partition['development_scenes'][0]
    elif mutation == 'membership':
        partition['train_scenes'][0]['name'] = 'unofficial-scene'
    elif mutation == 'seed':
        partition['seed'] += 1
    elif mutation == 'tokens':
        partition['evaluation_scenes'][0]['token'] = partition['train_scenes'][0]['token']
    elif mutation == 'smoke':
        partition['smoke_scenes'][0] = partition['evaluation_scenes'][0]
    else:
        partition['keyframe_counts']['evaluation'] += 1

    _refresh_digest(partition)
    with pytest.raises(ValueError):
        validate_experiment_partition(partition)


def test_checkpoint_binding_requires_pretraining_partition_and_exact_population(partition_files: Tuple) -> None:
    path, partition = partition_files
    checkpoint = _checkpoint(path.parent / 'detector.pt', partition)
    source_path = path.parent / 'source.json'
    original = path.read_bytes()
    with pytest.raises(ValueError, match='700 official'):
        freeze_adversarial_experiment(checkpoint, path, source_path)

    frozen = freeze_adversarial_experiment(checkpoint, path, source_path, partition_path=path)
    assert path.read_bytes() == original
    assert frozen[0]['schema_version'] == 2
    assert frozen[1] == partition
    assert load_adversarial_experiment(path, source_path) == frozen
    with pytest.raises(ValueError, match='pretraining partition seed'):
        freeze_adversarial_experiment(checkpoint, path, source_path, partition_path=path, seed=43)

    saved = torch.load(checkpoint, weights_only=True)
    saved['contract']['val_dataset']['sample_tokens'][0] = partition['evaluation_scenes'][0]['token']
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match='population/order'):
        load_adversarial_experiment(path, source_path)


def test_frozen_publication_reuses_identical_files_and_rejects_different_partition(partition_files: Tuple) -> None:
    path, partition = partition_files
    detector = path.parent / 'detector_scenes.json'
    before = path.read_bytes()
    save_experiment_manifests(partition, path, detector)
    timestamp = detector.stat().st_mtime_ns
    save_experiment_manifests(partition, path, detector)
    assert path.read_bytes() == before
    assert detector.stat().st_mtime_ns == timestamp
    changed = build_experiment_partition(path.parent, seed=43)
    with pytest.raises(FileExistsError, match='differs'):
        save_experiment_manifests(changed, path, detector)

    checkpoint = _checkpoint(path.parent / 'detector.pt', partition)
    other = path.parent / 'other.json'
    other.write_text(json.dumps(changed))
    source = path.parent / 'source.json'
    with pytest.raises(ValueError, match='exactly the frozen'):
        freeze_adversarial_experiment(checkpoint, other, source, partition_path=other, seed=43)

    assert not source.exists()


@pytest.mark.parametrize('subset,count', [('development', 50), ('evaluation', 100), ('smoke', 2)])
def test_frozen_inference_uses_explicit_partition_not_detector_validation(
    partition_files: Tuple,
    monkeypatch: pytest.MonkeyPatch,
    subset: str,
    count: int
) -> None:
    path, partition = partition_files
    checkpoint = _checkpoint(path.parent / 'detector.pt', partition)
    source = path.parent / 'source.json'
    freeze_adversarial_experiment(checkpoint, path, source, partition_path=path)
    selected = []

    def capture(
        *args: object,
        evaluation_manifest: SceneSplitManifest,
        **kwargs: object
    ) -> NoReturn:
        selected.extend(scene.token for scene in evaluation_manifest.validation_scenes)
        raise RuntimeError("Captured the inference population before model execution.")

    monkeypatch.setattr('src.engine.adversarial.load_bevformer_inference', capture)
    config = RobustnessEvaluationConfig(
        manifest_path=str(path),
        source_path=str(source),
        subset=subset,
        dataroot=str(path.parent),
        output_dir=str(path.parent / 'outputs'),
        logging_dir=str(path.parent / 'logs')
    )
    with pytest.raises(RuntimeError, match='Captured'):
        evaluate_clean_reference(config, 'test')

    assert len(selected) == count
    assert selected == [scene['token'] for scene in partition[f'{subset}_scenes']]
