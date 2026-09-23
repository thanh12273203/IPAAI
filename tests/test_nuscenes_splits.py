import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import pytest
from nuscenes.utils.splits import create_splits_scenes

from src.utils.data import (
    SceneReference,
    SceneSplitManifest,
    build_nuscenes_manifest,
    build_scene_split_manifest,
    load_scene_split_manifest,
    resolve_official_train_scenes,
    save_scene_split_manifest,
    validate_scene_split_manifest
)


def _official_train_scenes(count: int = 12) -> List[Dict[str, str]]:
    return [
        {'name': f'scene-{index:04d}', 'token': f'token-{index:04d}'}
        for index in range(count)
    ]


def test_scene_split_is_reproducible_independent_of_input_order() -> None:
    scenes = _official_train_scenes()

    first = build_scene_split_manifest(
        scenes,
        subset_size=8,
        validation_fraction=0.25,
        seed=17
    )
    second = build_scene_split_manifest(
        list(reversed(scenes)),
        subset_size=8,
        validation_fraction=0.25,
        seed=17
    )

    assert first == second
    assert len(first.selected_scenes) == 8
    assert len(first.train_scenes) == 6
    assert len(first.validation_scenes) == 2


def test_scene_split_has_disjoint_complete_partitions() -> None:
    manifest = build_scene_split_manifest(
        _official_train_scenes(),
        subset_size=10,
        validation_fraction=0.2,
        seed=4
    )

    train_tokens = {scene.token for scene in manifest.train_scenes}
    validation_tokens = {scene.token for scene in manifest.validation_scenes}
    selected_tokens = {scene.token for scene in manifest.selected_scenes}

    assert train_tokens.isdisjoint(validation_tokens)
    assert train_tokens.union(validation_tokens) == selected_tokens
    validate_scene_split_manifest(manifest)


def test_scene_split_manifest_round_trip(tmp_path: Path) -> None:
    manifest = build_scene_split_manifest(
        _official_train_scenes(),
        subset_size=8,
        validation_fraction=0.25,
        seed=31
    )
    path = save_scene_split_manifest(
        manifest,
        tmp_path / 'splits' / 'manifest.json'
    )

    loaded = load_scene_split_manifest(path)

    assert loaded == manifest


def test_scene_split_rejects_duplicate_official_scene_name() -> None:
    scenes = _official_train_scenes()
    scenes.append({'name': scenes[0]['name'], 'token': 'different-token'})

    with pytest.raises(ValueError, match='duplicate scene names'):
        build_scene_split_manifest(scenes, subset_size=8)


def test_scene_split_rejects_partition_overlap() -> None:
    manifest = build_scene_split_manifest(
        _official_train_scenes(),
        subset_size=8,
        validation_fraction=0.25,
        seed=9
    )
    overlapping_validation = [manifest.train_scenes[0]]
    overlapping_manifest = replace(
        manifest,
        validation_scenes=overlapping_validation
    )

    with pytest.raises(ValueError, match='overlap'):
        validate_scene_split_manifest(overlapping_manifest)


def test_scene_split_rejects_subset_larger_than_official_training_set() -> None:
    with pytest.raises(ValueError, match='exceeds'):
        build_scene_split_manifest(_official_train_scenes(4), subset_size=5)


def test_scene_split_rejects_invalid_manifest_json(tmp_path: Path) -> None:
    path = tmp_path / 'invalid.json'
    path.write_text('{not valid json', encoding='utf-8')

    with pytest.raises(ValueError, match='Invalid JSON'):
        load_scene_split_manifest(path)


@pytest.fixture
def scene_table() -> List[Dict[str, str]]:
    splits = create_splits_scenes()
    return [
        {'name': name, 'token': f'token-{name}'}
        for name in splits['train'] + splits['val']
    ]


def test_official_resolution_excludes_validation_and_ignores_order(
    scene_table: List[Dict[str, str]]
) -> None:
    resolved = resolve_official_train_scenes(scene_table)
    splits = create_splits_scenes()

    assert resolved == resolve_official_train_scenes(
        list(reversed(scene_table))
    )
    assert {scene['name'] for scene in resolved} == set(splits['train'])
    assert {scene['name'] for scene in resolved}.isdisjoint(splits['val'])
    assert all(scene['token'] == f"token-{scene['name']}" for scene in resolved)


def test_missing_official_training_scene_fails_before_selection(
    scene_table: List[Dict[str, str]]
) -> None:
    with pytest.raises(ValueError, match='Missing official training scenes'):
        resolve_official_train_scenes(scene_table[1:])


@pytest.mark.parametrize('field', ['name', 'token'])
def test_official_resolution_rejects_duplicate_identities(
    scene_table: List[Dict[str, str]],
    field: str
) -> None:
    # Include an identity collision with a held-out scene, not just within train.
    scene_table[-1][field] = scene_table[0][field]
    with pytest.raises(ValueError, match='duplicate scene'):
        resolve_official_train_scenes(scene_table)


@pytest.mark.parametrize('partition', ['train_scenes', 'validation_scenes'])
def test_wrong_name_for_selected_token_is_rejected(
    tmp_path: Path,
    partition: str
) -> None:
    manifest = build_scene_split_manifest(
        _official_train_scenes(),
        subset_size=8
    )
    payload = manifest.to_dict()
    payload[partition][0]['name'] = 'wrong-name'

    with pytest.raises(ValueError, match='name/token mismatch'):
        SceneSplitManifest.from_dict(payload)

    altered = list(getattr(manifest, partition))
    altered[0] = SceneReference('wrong-name', altered[0].token)
    with pytest.raises(ValueError, match='name/token mismatch'):
        save_scene_split_manifest(
            replace(manifest, **{partition: altered}),
            tmp_path / 'bad.json'
        )


def test_cross_partition_name_reuse_is_rejected() -> None:
    manifest = build_scene_split_manifest(
        _official_train_scenes(),
        subset_size=8
    )
    payload = manifest.to_dict()
    payload['validation_scenes'][0]['name'] = payload['train_scenes'][0]['name']

    with pytest.raises(ValueError, match='name/token mismatch'):
        SceneSplitManifest.from_dict(payload)


def test_build_from_metadata_reproducible_and_persisted(
    tmp_path: Path,
    scene_table: List[Dict[str, str]]
) -> None:
    metadata_dir = tmp_path / 'v1.0-trainval'
    metadata_dir.mkdir()
    scene_path = metadata_dir / 'scene.json'
    scene_path.write_text(json.dumps(scene_table), encoding='utf-8')
    first = build_nuscenes_manifest(tmp_path)
    scene_path.write_text(
        json.dumps(list(reversed(scene_table))),
        encoding='utf-8'
    )
    second = build_nuscenes_manifest(tmp_path)
    save_scene_split_manifest(first, tmp_path / 'first.json')
    save_scene_split_manifest(second, tmp_path / 'second.json')

    assert first == second
    assert len(first.selected_scenes) == 200
    assert len(first.validation_scenes) == 20
    assert len(first.train_scenes) == 180
    assert {scene.name for scene in first.selected_scenes} <= set(
        create_splits_scenes()['train']
    )
    assert (tmp_path / 'first.json').read_bytes() == (
        tmp_path / 'second.json'
    ).read_bytes()
    assert load_scene_split_manifest(tmp_path / 'first.json') == first


@pytest.mark.parametrize('version', ['v1.0-mini', 'v1.0-test', '../outside'])
def test_build_rejects_unsupported_versions(
    tmp_path: Path,
    version: str
) -> None:
    with pytest.raises(ValueError, match='Only dataset_version'):
        build_nuscenes_manifest(tmp_path, dataset_version=version)


def test_build_reports_missing_or_malformed_scene_metadata(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_nuscenes_manifest(tmp_path)

    metadata_dir = tmp_path / 'v1.0-trainval'
    metadata_dir.mkdir()
    scene_path = metadata_dir / 'scene.json'
    scene_path.write_text('{invalid', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid JSON scene metadata'):
        build_nuscenes_manifest(tmp_path)

    scene_path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='sequence of scene records'):
        build_nuscenes_manifest(tmp_path)


def test_manifest_cli_and_overwrite_policy(
    tmp_path: Path,
    scene_table: List[Dict[str, str]]
) -> None:
    metadata_dir = tmp_path / 'v1.0-trainval'
    metadata_dir.mkdir()
    (metadata_dir / 'scene.json').write_text(
        json.dumps(scene_table),
        encoding='utf-8'
    )
    output = tmp_path / 'manifest.json'
    repo_root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        'scripts/build_nuscenes_manifest.py',
        '--dataroot',
        str(tmp_path),
        '--output',
        str(output),
        '--subset-size',
        '10',
        '--validation-fraction',
        '0.2',
        '--seed',
        '17'
    ]
    environment = dict(os.environ, PYTHONPATH=str(repo_root))
    result = subprocess.run(
        command,
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert '10 scenes (8 train, 2 model-validation)' in result.stdout
    assert load_scene_split_manifest(output).seed == 17
    original = output.read_bytes()
    repeated = subprocess.run(
        command,
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60
    )
    assert repeated.returncode != 0
    assert output.read_bytes() == original
    overwritten = subprocess.run(
        command + ['--overwrite'],
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60
    )
    assert overwritten.returncode == 0, overwritten.stderr
    assert output.read_bytes() == original
