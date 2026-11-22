import hashlib
import json
import os
import random
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Union

from nuscenes.utils.splits import create_splits_scenes

from .nuscenes_metadata import iter_metadata_records
from .nuscenes_splits import SceneReference, SceneSplitManifest, validate_scene_split_manifest


def _partition_digest(payload: Dict) -> str:
    content = {key: value for key, value in payload.items() if key != 'partition_sha256'}
    return hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()


def validate_experiment_partition(partition: Dict) -> None:
    """
    Verify the fixed official 700/50/100 membership, selection and content digest.

    Parameters
    ----------
    partition : Dict
        Independent pretraining partition, including metadata identities.
    """
    if partition.get('protocol') != 'nuscenes_700_50_100_v1' or partition.get('schema_version') != 2:
        raise ValueError("Expected the versioned 700/50/100 experiment partition.")
    if partition.get('dataset_version') != 'v1.0-trainval':
        raise ValueError("The experiment partition requires nuScenes trainval.")
    if type(partition.get('seed')) is not int or partition['seed'] < 0:
        raise ValueError("Partition seed must be a nonnegative integer.")
    if partition.get('partition_algorithm') != 'sorted_scene_references_python_random_shuffle_v1':
        raise ValueError("Unsupported experiment partition algorithm.")
    if partition.get('partition_sha256') != _partition_digest(partition):
        raise ValueError("Experiment partition digest does not match its contents.")

    official = create_splits_scenes()
    groups = {}
    for split, count in (('train', 700), ('development', 50), ('evaluation', 100)):
        references = [SceneReference(**record) for record in partition[f'{split}_scenes']]
        if (
            len(references) != count
            or len({scene.name for scene in references}) != count
            or len({scene.token for scene in references}) != count
            or any(not scene.name or not scene.token for scene in references)
        ):
            raise ValueError(f"Expected {count} unique {split} scene identities.")

        groups[split] = references

    train = groups['train']
    validation = groups['development'] + groups['evaluation']
    all_scenes = train + validation
    if (
        {scene.name for scene in train} != set(official['train'])
        or {scene.name for scene in validation} != set(official['val'])
        or len({scene.token for scene in all_scenes}) != 850
    ):
        raise ValueError("Partition must exactly cover disjoint official train and validation scenes.")

    shuffled = sorted(validation, key=lambda scene: (scene.name, scene.token))
    random.Random(partition['seed']).shuffle(shuffled)
    expected_development = sorted(shuffled[:50], key=lambda scene: scene.name)
    expected_evaluation = sorted(shuffled[50:], key=lambda scene: scene.name)
    smoke_count = partition.get('smoke_scene_count')
    if type(smoke_count) is not int or not 1 <= smoke_count <= 50:
        raise ValueError("Smoke count must be an integer from one to fifty.")
    if (
        train != sorted(train, key=lambda scene: scene.name)
        or groups['development'] != expected_development
        or groups['evaluation'] != expected_evaluation
        or partition['smoke_scenes'] != [
            asdict(scene) for scene in sorted(shuffled[:smoke_count], key=lambda scene: scene.name)
        ]
    ):
        raise ValueError("Scene selection does not match the frozen seed and algorithm.")

    metadata = partition['scene_metadata']
    if set(metadata) != {scene.token for scene in all_scenes}:
        raise ValueError("Scene metadata must describe all partition members exactly.")

    for split, scenes in groups.items():
        counts = [metadata[scene.token]['keyframes'] for scene in scenes]
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError("Each selected scene must contain annotated keyframes.")
        if partition['keyframe_counts'][split] != sum(counts):
            raise ValueError("Partition frame counts do not match its scenes.")


def build_experiment_partition(
    dataroot: Union[str, Path],
    seed: int = 42,
    smoke_scene_count: int = 2
) -> Dict:
    """
    Partition official scenes before training using metadata alone.

    Parameters
    ----------
    dataroot : str or Path
        Installed nuScenes root. No images, annotations or old scores are read.
    seed : int
        Local shuffle seed applied to sorted official validation scene identities.
    smoke_scene_count : int
        Number of complete development scenes in the fixed smoke subset.

    Returns
    -------
    Dict
        Versioned partition with identities, chain counts and metadata hashes.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("Partition seed must be a nonnegative integer.")
    if type(smoke_scene_count) is not int or not 1 <= smoke_scene_count <= 50:
        raise ValueError("Smoke count must be an integer from one to fifty.")

    root = Path(dataroot) / 'v1.0-trainval'
    scenes = list(iter_metadata_records(root / 'scene.json'))
    by_name = {scene['name']: scene for scene in scenes}
    if len(by_name) != len(scenes) or len({scene['token'] for scene in scenes}) != len(scenes):
        raise ValueError("Installed scene metadata has duplicate identities.")

    official = create_splits_scenes()
    train = [by_name[name] for name in sorted(official['train'])]
    validation = [by_name[name] for name in sorted(official['val'])]
    random.Random(seed).shuffle(validation)
    groups = {'train': train, 'development': validation[:50], 'evaluation': validation[50:]}
    sample_records = list(iter_metadata_records(root / 'sample.json'))
    samples = {sample['token']: sample for sample in sample_records}
    if len(samples) != len(sample_records):
        raise ValueError("Installed sample metadata has duplicate tokens.")

    logs = {record['token']: record for record in iter_metadata_records(root / 'log.json')}
    metadata = {}
    sample_hashes = {}
    for split, references in groups.items():
        tokens = []
        for scene in sorted(references, key=lambda item: item['name']):
            token, previous, timestamp = scene['first_sample_token'], '', -1
            visited = set()
            while token:
                sample = samples[token]
                if (
                    token in visited or sample['scene_token'] != scene['token']
                    or sample['prev'] != previous or sample['timestamp'] <= timestamp
                ):
                    raise ValueError("Invalid annotated scene chain in partition metadata.")

                visited.add(token)
                tokens.append(token)
                previous, timestamp, token = token, sample['timestamp'], sample['next']

            if len(visited) != scene['nbr_samples'] or previous != scene['last_sample_token']:
                raise ValueError("Incomplete annotated scene chain in partition metadata.")

            description = scene.get('description', '')
            metadata[scene['token']] = {
                'keyframes': len(visited),
                'location': logs[scene['log_token']]['location'],
                'description': description,
                'rain_mentioned': 'rain' in description.lower(),
                'night_mentioned': 'night' in description.lower()
            }

        sample_hashes[split] = hashlib.sha256(json.dumps(tokens).encode('utf-8')).hexdigest()

    partition = {
        'schema_version': 2,
        'protocol': 'nuscenes_700_50_100_v1',
        'dataset_version': 'v1.0-trainval',
        'seed': seed,
        'partition_algorithm': 'sorted_scene_references_python_random_shuffle_v1',
        'smoke_scene_count': smoke_scene_count,
        'scene_execution': 'complete_scenes_chronological_keyframes',
        'evaluation_scope': "Internal official-validation evaluation partition with prior experimental exposure.",
        **{
            f'{split}_scenes': [
                {'name': scene['name'], 'token': scene['token']}
                for scene in sorted(references, key=lambda item: item['name'])
            ]
            for split, references in groups.items()
        },
        'smoke_scenes': [
            {'name': scene['name'], 'token': scene['token']}
            for scene in sorted(validation[:smoke_scene_count], key=lambda item: item['name'])
        ],
        'scene_metadata': metadata,
        'keyframe_counts': {
            split: sum(metadata[scene['token']]['keyframes'] for scene in references)
            for split, references in groups.items()
        },
        'sample_order_sha256': sample_hashes,
        'metadata_sha256': {
            name: hashlib.sha256((root / f'{name}.json').read_bytes()).hexdigest()
            for name in ('scene', 'sample', 'log')
        }
    }
    partition['partition_sha256'] = _partition_digest(partition)
    validate_experiment_partition(partition)
    return partition


def load_experiment_partition(path: Union[str, Path], dataroot: Optional[Union[str, Path]] = None) -> Dict:
    """
    Load a frozen partition and optionally verify installed metadata hashes.

    Parameters
    ----------
    path : str or Path
        Independent pretraining JSON partition.
    dataroot : str or Path, optional
        Verify metadata identities at this root without loading evaluation images.

    Returns
    -------
    Dict
        Validated partition; never regenerated or overwritten here.
    """
    partition = json.loads(Path(path).read_text(encoding='utf-8'))
    validate_experiment_partition(partition)
    if dataroot is not None:
        root = Path(dataroot) / partition['dataset_version']
        for name, expected in partition['metadata_sha256'].items():
            if hashlib.sha256((root / f'{name}.json').read_bytes()).hexdigest() != expected:
                raise ValueError(f"Installed `{name}` metadata differs from the frozen partition.")

    return partition


def experiment_scene_manifest(partition: Dict, subset: str = 'development') -> SceneSplitManifest:
    """
    Pair official training scenes with one explicitly selected frozen partition.

    Parameters
    ----------
    partition : Dict
        Validated 700/50/100 experiment partition.
    subset : str
        `development` for training validation, or explicit evaluation/smoke inference.

    Returns
    -------
    SceneSplitManifest
        Compatible detector manifest; evaluation is never included by default.
    """
    validate_experiment_partition(partition)
    if subset not in ('development', 'evaluation', 'smoke'):
        raise ValueError("Select development, evaluation or smoke scenes explicitly.")

    train = [SceneReference(**record) for record in partition['train_scenes']]
    validation = [SceneReference(**record) for record in partition[f'{subset}_scenes']]
    manifest = SceneSplitManifest(
        dataset_version=partition['dataset_version'],
        seed=partition['seed'],
        subset_size=len(train) + len(validation),
        validation_fraction=len(validation) / (len(train) + len(validation)),
        selected_scenes=sorted(train + validation, key=lambda scene: scene.name),
        train_scenes=train,
        validation_scenes=validation
    )
    validate_scene_split_manifest(manifest)
    return manifest


def save_experiment_manifests(
    partition: Dict,
    partition_path: Union[str, Path],
    detector_path: Union[str, Path]
) -> None:
    """
    Publish independent and detector manifests without replacing existing files.

    Parameters
    ----------
    partition : Dict
        Validated pretraining partition.
    partition_path : str or Path
        Independent partition destination.
    detector_path : str or Path
        Train/development detector manifest destination.

    Notes
    -----
    Each file is atomic. Identical reruns finish interrupted publication; a
    conflicting existing file fails before either destination is changed.
    """
    partition_path, detector_path = Path(partition_path), Path(detector_path)
    if partition_path.resolve() == detector_path.resolve():
        raise ValueError("Partition and detector manifest need distinct destinations.")

    artifacts = (
        (partition_path, partition),
        (detector_path, experiment_scene_manifest(partition).to_dict())
    )
    for path, payload in artifacts:
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != payload:
            raise FileExistsError(f"Frozen manifest differs from existing file: {path}")

    for path, payload in artifacts:
        if path.exists():
            continue

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write((json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8'))
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise

        try:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if json.loads(path.read_text(encoding='utf-8')) != payload:
                    raise FileExistsError(f"Concurrent manifest differs: {path}")
        finally:
            temporary.unlink(missing_ok=True)
