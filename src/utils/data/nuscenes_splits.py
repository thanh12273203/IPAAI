import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Union

MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SceneReference:
    """
    Stable identifier for one nuScenes scene.

    Parameters
    ----------
    name : str
        Human-readable nuScenes scene name.
    token : str
        nuScenes scene table token.
    """

    name: str
    token: str


@dataclass(frozen=True)
class SceneSplitManifest:
    """
    Persisted deterministic scene-level train/model-validation split.

    Parameters
    ----------
    dataset_version : str
        nuScenes dataset version used to obtain the official training scenes.
    seed : int
        Seed used to select and partition scenes.
    subset_size : int
        Number of selected official training scenes.
    validation_fraction : float
        Fraction of selected scenes assigned to model validation.
    selected_scenes : List[SceneReference]
        Complete selected scene subset before its train/validation partition.
    train_scenes : List[SceneReference]
        Complete scenes used for model training.
    validation_scenes : List[SceneReference]
        Complete scenes used for BEVFormer model validation.
    schema_version : int
        Version of the JSON manifest schema.
    """

    dataset_version: str
    seed: int
    subset_size: int
    validation_fraction: float
    selected_scenes: List[SceneReference]
    train_scenes: List[SceneReference]
    validation_scenes: List[SceneReference]
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the manifest to a JSON-serializable dictionary.

        Returns
        -------
        Dict[str, Any]
            Serialized manifest payload.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> 'SceneSplitManifest':
        """
        Build a manifest from a deserialized JSON payload.

        Parameters
        ----------
        payload : Mapping[str, Any]
            JSON-decoded manifest data.

        Returns
        -------
        SceneSplitManifest
            Validated manifest instance.
        """
        required_keys = {
            'dataset_version',
            'seed',
            'subset_size',
            'validation_fraction',
            'selected_scenes',
            'train_scenes',
            'validation_scenes',
            'schema_version'
        }
        missing_keys = required_keys.difference(payload)
        if missing_keys:
            raise ValueError(f"Manifest is missing required keys: {sorted(missing_keys)}.")

        if payload['schema_version'] != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported manifest schema_version "
                f"{payload['schema_version']}; "
                f"expected {MANIFEST_SCHEMA_VERSION}."
            )

        manifest = cls(
            dataset_version=str(payload['dataset_version']),
            seed=int(payload['seed']),
            subset_size=int(payload['subset_size']),
            validation_fraction=float(payload['validation_fraction']),
            selected_scenes=_parse_scene_references(
                payload['selected_scenes'],
                'selected_scenes'
            ),
            train_scenes=_parse_scene_references(
                payload['train_scenes'],
                'train_scenes'
            ),
            validation_scenes=_parse_scene_references(
                payload['validation_scenes'],
                'validation_scenes'
            ),
            schema_version=int(payload['schema_version'])
        )
        validate_scene_split_manifest(manifest)
        return manifest


def resolve_official_train_scenes(
    scene_records: Sequence[Mapping[str, Any]]
) -> List[Dict[str, str]]:
    from nuscenes.utils.splits import create_splits_scenes

    references = _parse_scene_references(scene_records, 'scene_records')
    _validate_unique_scene_references(references, 'scene_records')
    splits = create_splits_scenes()
    train_names = set(splits['train'])
    if train_names.intersection(splits['val']):
        raise ValueError("Official training and validation scene names overlap.")

    scenes_by_name = {scene.name: scene for scene in references}
    missing_names = train_names.difference(scenes_by_name)
    if missing_names:
        raise ValueError(
            f"Missing official training scenes in scene metadata: {sorted(missing_names)}."
        )

    return [asdict(scenes_by_name[name]) for name in sorted(train_names)]


def build_nuscenes_manifest(
    dataroot: Union[str, Path],
    dataset_version: str = 'v1.0-trainval',
    subset_size: int = 200,
    validation_fraction: float = 0.1,
    seed: int = 42,
    official_split: bool = False
) -> SceneSplitManifest:
    """
    Build a manifest from installed trainval scene metadata and official splits.

    Parameters
    ----------
    dataroot : str or Path
        Dataset root containing `v1.0-trainval/scene.json`.
    dataset_version : str
        Must be `'v1.0-trainval'` for this baseline.
    subset_size : int
        Number of complete training scenes to select.
    validation_fraction : float
        Fraction reserved for model validation within the selected subset.
    seed : int
        Local selection and partition seed; recorded but unused for official splits.
    official_split : bool
        Use all 700 official training scenes and 150 official validation scenes.
        Subset size and validation fraction apply only when False.

    Returns
    -------
    SceneSplitManifest
        Manifest using either the training subset or the full official split.
    """
    if dataset_version != 'v1.0-trainval':
        raise ValueError("Only dataset_version='v1.0-trainval' is supported.")

    scene_path = Path(dataroot) / dataset_version / 'scene.json'
    try:
        scene_records = json.loads(scene_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON scene metadata: {scene_path}") from error

    official_scenes = resolve_official_train_scenes(scene_records)
    if official_split:
        from nuscenes.utils.splits import create_splits_scenes

        records = {record['name']: SceneReference(record['name'], record['token']) for record in scene_records}
        validation_names = set(create_splits_scenes()['val'])
        missing = validation_names.difference(records)
        if missing:
            raise ValueError(f"Missing official validation scenes in scene metadata: {sorted(missing)}.")

        train = [SceneReference(**record) for record in official_scenes]
        validation = [records[name] for name in sorted(validation_names)]
        manifest = SceneSplitManifest(
            dataset_version=dataset_version,
            seed=seed,
            subset_size=len(train) + len(validation),
            validation_fraction=len(validation) / (len(train) + len(validation)),
            selected_scenes=sorted(train + validation, key=lambda scene: scene.name),
            train_scenes=train,
            validation_scenes=validation
        )
        validate_scene_split_manifest(manifest)
        return manifest

    return build_scene_split_manifest(
        official_scenes,
        dataset_version=dataset_version,
        subset_size=subset_size,
        validation_fraction=validation_fraction,
        seed=seed
    )


def build_scene_split_manifest(
    official_train_scenes: Sequence[Mapping[str, Any]],
    dataset_version: str = 'v1.0-trainval',
    subset_size: int = 200,
    validation_fraction: float = 0.1,
    seed: int = 42
) -> SceneSplitManifest:
    """
    Select and partition complete official training scenes deterministically.

    The input order does not influence the result. Complete scenes, rather than
    individual frames, are assigned to either training or model validation.

    Parameters
    ----------
    official_train_scenes : Sequence[Mapping[str, Any]]
        Official nuScenes training-scene records containing `name` and
        `token` keys.
    dataset_version : str
        nuScenes dataset version associated with the supplied scene list.
    subset_size : int
        Number of complete scenes to select from the official training set.
    validation_fraction : float
        Fraction of selected scenes assigned to model validation.
    seed : int
        Local random seed used for selection and partitioning.

    Returns
    -------
    SceneSplitManifest
        Validated, reproducible scene selection and partition.
    """
    official_references = _parse_scene_references(
        official_train_scenes,
        'official_train_scenes'
    )
    _validate_unique_scene_references(
        official_references,
        'official_train_scenes'
    )
    if not dataset_version:
        raise ValueError("dataset_version must be a non-empty string.")
    if subset_size <= 1:
        raise ValueError("subset_size must be greater than one.")
    if subset_size > len(official_references):
        raise ValueError(
            f"subset_size {subset_size} exceeds {len(official_references)} official training scenes."
        )
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1.")

    validation_size = round(subset_size * validation_fraction)
    validation_size = min(max(validation_size, 1), subset_size - 1)
    ordered_references = sorted(
        official_references,
        key=lambda scene: scene.name
    )
    rng = random.Random(seed)
    selected_scenes = rng.sample(ordered_references, subset_size)
    validation_scenes = rng.sample(selected_scenes, validation_size)
    validation_tokens = {scene.token for scene in validation_scenes}
    train_scenes = [scene for scene in selected_scenes if scene.token not in validation_tokens]
    manifest = SceneSplitManifest(
        dataset_version=dataset_version,
        seed=seed,
        subset_size=subset_size,
        validation_fraction=validation_fraction,
        selected_scenes=selected_scenes,
        train_scenes=train_scenes,
        validation_scenes=validation_scenes
    )
    validate_scene_split_manifest(manifest)
    return manifest


def validate_scene_split_manifest(manifest: SceneSplitManifest) -> None:
    """
    Validate selection completeness and train/validation split integrity.

    Parameters
    ----------
    manifest : SceneSplitManifest
        Manifest to validate.

    Raises
    ------
    ValueError
        If scene identities are duplicated, partitions overlap, or the selected
        subset does not exactly equal the partition union.
    """
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported manifest schema_version "
            f"{manifest.schema_version}; expected {MANIFEST_SCHEMA_VERSION}."
        )

    if not manifest.dataset_version:
        raise ValueError("dataset_version must be a non-empty string.")
    if manifest.subset_size <= 1:
        raise ValueError("subset_size must be greater than one.")
    if len(manifest.selected_scenes) != manifest.subset_size:
        raise ValueError("subset_size does not match the number of selected_scenes.")
    if not 0.0 < manifest.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1.")
    if not manifest.train_scenes or not manifest.validation_scenes:
        raise ValueError("Both train_scenes and validation_scenes must be non-empty.")

    _validate_unique_scene_references(
        manifest.selected_scenes,
        'selected_scenes'
    )
    _validate_unique_scene_references(manifest.train_scenes, 'train_scenes')
    _validate_unique_scene_references(
        manifest.validation_scenes,
        'validation_scenes'
    )
    selected_tokens = {scene.token for scene in manifest.selected_scenes}
    train_tokens = {scene.token for scene in manifest.train_scenes}
    validation_tokens = {scene.token for scene in manifest.validation_scenes}
    overlap = train_tokens.intersection(validation_tokens)
    if overlap:
        raise ValueError(f"train_scenes and validation_scenes overlap: {sorted(overlap)}.")
    if train_tokens.union(validation_tokens) != selected_tokens:
        raise ValueError("The train/validation scene union must exactly match selected_scenes.")

    selected_names = {scene.token: scene.name for scene in manifest.selected_scenes}
    for scene in manifest.train_scenes + manifest.validation_scenes:
        if selected_names[scene.token] != scene.name:
            raise ValueError(
                f"Scene name/token mismatch for token '{scene.token}': "
                f"expected '{selected_names[scene.token]}', "
                f"got '{scene.name}'."
            )


def save_scene_split_manifest(
    manifest: SceneSplitManifest,
    path: Union[str, Path],
    *,
    overwrite: bool = True
) -> Path:
    """
    Validate and persist a scene split manifest as formatted JSON.

    Parameters
    ----------
    manifest : SceneSplitManifest
        Manifest to persist.
    path : str or Path
        Destination JSON file.
    overwrite : bool
        Whether an existing destination may be replaced. Defaults to the
        original save behavior; the CLI disables replacement unless requested.

    Returns
    -------
    Path
        Destination path.
    """
    validate_scene_split_manifest(manifest)
    manifest_path = Path(path)
    if manifest_path.suffix.lower() != '.json':
        raise ValueError("Manifest path must use the '.json' suffix.")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'w' if overwrite else 'x'
    with manifest_path.open(mode, encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + '\n')

    return manifest_path


def load_scene_split_manifest(path: Union[str, Path]) -> SceneSplitManifest:
    """
    Load and validate a persisted scene split manifest.

    Parameters
    ----------
    path : str or Path
        Source JSON manifest file.

    Returns
    -------
    SceneSplitManifest
        Validated persisted manifest.
    """
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Scene split manifest does not exist: {manifest_path}")

    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON scene split manifest: {manifest_path}") from error

    if not isinstance(payload, Mapping):
        raise ValueError("Scene split manifest must contain a JSON object.")

    return SceneSplitManifest.from_dict(payload)


def _parse_scene_references(
    records: Sequence[Mapping[str, Any]],
    field_name: str
) -> List[SceneReference]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError(f"{field_name} must be a sequence of scene records.")

    references = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"{field_name}[{index}] must be a mapping.")

        name = record.get('name')
        token = record.get('token')
        if not isinstance(name, str) or not name:
            raise ValueError(f"{field_name}[{index}]`['name']` must be a non-empty string.")
        if not isinstance(token, str) or not token:
            raise ValueError(f"{field_name}[{index}]`['token']` must be a non-empty string.")

        references.append(SceneReference(name=name, token=token))

    return references


def _validate_unique_scene_references(
    scenes: Sequence[SceneReference],
    field_name: str
) -> None:
    for scene in scenes:
        if not isinstance(scene, SceneReference):
            raise ValueError(f"{field_name} must contain SceneReference instances.")
        if not isinstance(scene.name, str) or not scene.name.strip():
            raise ValueError(f"{field_name} contains an invalid scene name.")
        if not isinstance(scene.token, str) or not scene.token.strip():
            raise ValueError(f"{field_name} contains an invalid scene token.")

    names = [scene.name for scene in scenes]
    tokens = [scene.token for scene in scenes]
    if len(set(names)) != len(names):
        raise ValueError(f"{field_name} contains duplicate scene names.")
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"{field_name} contains duplicate scene tokens.")
