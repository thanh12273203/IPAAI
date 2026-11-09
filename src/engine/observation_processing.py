import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Protocol

import torch
from torch import Tensor

from .adversarial_corpus import (
    _candidate,
    _commit_observation,
    _json_payload,
    _normalized_config,
    _prediction_tensors,
    _setup,
    _write_json
)
from .temporal import TemporalBEVState
from ..configs import PGDCorpusConfig
from ..contracts import BEVBatch, JSONValue
from ..models import GaussianFlowPure
from ..utils import NuScenesDetectionMetrics
from ..utils.data import (
    CAMERA_CHANNELS,
    AdversarialReplayDataset,
    artifact_sha256,
    bevformer_collate_fn,
    move_batch_to_device,
    replay_adversarial_observation
)


@dataclass(frozen=True)
class InferenceObservation:
    """
    Current RGB and calibration available to an inference-time processor.

    Parameters
    ----------
    images : Tensor
        Resized FP32 RGB in `[0, 1]`, shaped `[1, 6, 3, H, W]`.
    camera_intrinsics : Tensor
        Resized pixel intrinsics, shaped `[1, 6, 3, 3]`.
    camera_from_ego : Tensor
        Current ego-to-camera transforms, shaped `[1, 6, 4, 4]`.
    ego_to_global : Tensor
        Current ego-to-global pose, shaped `[1, 4, 4]`.
    sample_token : str
        Observation identity for reproducible camera noise, without annotations.

    Notes
    -----
    The evaluation adapter supplies detached copies, without labels, clean
    reference images, attack metadata or another arm's memory. This initial
    interface uses no LiDAR or temporal-state input. Add those explicitly only
    when a real processor requires them; never pass the full evaluation batch.
    """

    images: Tensor
    camera_intrinsics: Tensor
    camera_from_ego: Tensor
    ego_to_global: Tensor
    sample_token: str = ''


@dataclass(frozen=True)
class ProcessedObservation:
    """
    Processed RGB with diagnostics and an explicit memory-update decision.

    Parameters
    ----------
    images : Tensor
        RGB with the same shape, device, dtype and calibration as the input.
    diagnostics : Dict[str, JSONValue]
        Processor diagnostics without evaluator annotations.
    update_memory : bool
        Whether the candidate may update memory in a temporal experiment.
        Isolated identity verification requires `True` and still commits clean
        history, as specified by the saved attack protocol.
    """

    images: Tensor
    diagnostics: Dict[str, JSONValue] = field(default_factory=dict)
    update_memory: bool = True


class ObservationProcessor(Protocol):
    """
    Transform one inference observation without accessing evaluation annotations.

    Notes
    -----
    Implement `__call__(observation)` returning a `ProcessedObservation`.
    Detector normalization follows processing; processors operate in RGB units.
    """

    def __call__(self, observation: InferenceObservation) -> ProcessedObservation:
        ...


class IdentityObservationProcessor:
    """
    Return RGB unchanged, allowing memory updates and reporting no sanitization.
    """

    def __call__(self, observation: InferenceObservation) -> ProcessedObservation:
        return ProcessedObservation(observation.images)


class FlowPureObservationProcessor:
    """
    Purify every camera with paired, sample-keyed Gaussian noise.

    Parameters
    ----------
    purifier : GaussianFlowPure
        Frozen velocity model and differentiable Euler sampler.
    seed : int
        Independent full-trajectory replicate seed. Clean and attacked arms
        share this seed; camera names and sample identities determine draws.
    camera_batch_size : int
        Maximum views per network call; noise is independent of batching.

    Notes
    -----
    Camera order follows `CAMERA_CHANNELS`. This adapter has no temporal state
    or access to labels, clean references or attack masks. Input gradients are
    preserved; ordinary replay supplies a no-gradient context externally.
    """

    def __init__(self, purifier: GaussianFlowPure, seed: int, camera_batch_size: int = 4) -> None:
        if type(seed) is not int or not 0 <= seed < 2 ** 63:
            raise ValueError("Replicate seed must be a nonnegative integer below `2**63`.")
        if type(camera_batch_size) is not int or not 1 <= camera_batch_size <= 6:
            raise ValueError("Camera batch size must be between one and six.")

        self.purifier = purifier.eval().requires_grad_(False)
        self.seed = seed
        self.camera_batch_size = camera_batch_size

    def noise(self, images: Tensor, sample_token: str) -> Tensor:
        """
        Return reproducible standard-normal draws for six ordered camera views.

        Parameters
        ----------
        images : Tensor
            FP32 camera images `[1, 6, 3, H, W]` whose shape/device set the draws.
        sample_token : str
            Nonempty keyframe identity, shared between paired comparison arms.

        Returns
        -------
        Tensor
            Independent per-camera Gaussian draws with the input shape.
        """
        if images.ndim != 5 or images.shape[:3] != (1, 6, 3) or not sample_token:
            raise ValueError("Require six ordered RGB views `[1, 6, 3, H, W]` and a sample token.")

        draws = []
        for camera in CAMERA_CHANNELS:
            key = f'flowpure-v1:{self.seed}:{sample_token}:{camera}'.encode('utf-8')
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2 ** 63)
            generator = torch.Generator(device=images.device).manual_seed(seed)
            draws.append(torch.randn(images.shape[2:], generator=generator, device=images.device, dtype=torch.float32))

        return torch.stack(draws).unsqueeze(0)

    def __call__(self, observation: InferenceObservation) -> ProcessedObservation:
        images = observation.images
        noise = self.noise(images, observation.sample_token)[0]
        results = []
        clipping = []
        for offset in range(0, 6, self.camera_batch_size):
            stop = offset + self.camera_batch_size
            # Match the purifier's strict-FP32 training without changing the
            # frozen detector's historical cuDNN precision policy.
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                benchmark_limit=torch.backends.cudnn.benchmark_limit,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False
            ):
                result = self.purifier(images[0, offset:stop], noise=noise[offset:stop])

            results.append(result.images)
            clipping.append(result.clipped_fraction)

        return ProcessedObservation(
            torch.cat(results).unsqueeze(0),
            {'clipped_fraction_by_camera': torch.cat(clipping).detach().cpu().tolist()}
        )


def _process_observation(
    processor: ObservationProcessor,
    images: Tensor,
    batch: BEVBatch
) -> ProcessedObservation:
    observation = InferenceObservation(
        images=images.detach().clone(),
        camera_intrinsics=batch['camera_intrinsics'][:, -1].detach().clone(),
        camera_from_ego=batch['camera_from_ego'][:, -1].detach().clone(),
        ego_to_global=batch['ego_to_global'][:, -1].detach().clone(),
        sample_token=batch['sample_tokens'][0]
    )
    return processor(observation)


@torch.no_grad()
def verify_identity_processing(
    config: PGDCorpusConfig,
    corpus_name: str,
    run_name: str,
    max_samples: Optional[int] = None
) -> Path:
    """
    Verify identity processing against saved isolated PGD with fresh inference.

    Parameters
    ----------
    config : PGDCorpusConfig
        Frozen corpus configuration. Runtime device, thread count, data location
        and report roots may differ from generation; attack settings may not.
    corpus_name : str
        Completed corpus directory under the configured artifact root.
    run_name : str
        New report directory name, distinct from the corpus name.
    max_samples : int, optional
        Verify only a chronological prefix starting at the first scene boundary.
        An omitted limit verifies all samples; partial reports are labeled.

    Returns
    -------
    Path
        New identity report with paired diagnostic metrics, exact identity
        checks, saved-prediction replay checks and current source hashes in logs.

    Notes
    -----
    Four comparison arms and a random-noise control maintain independent states
    with fixed clean prehistory. Processed PGD candidates never enter subsequent
    history. Saved predictions allow `rtol=1e-5` and
    `atol=1e-6`; identity pixels, outputs, candidate/committed state and metrics
    must match exactly. Historical corpus files and certificates are read-only.
    This verifies an identity adapter, not sanitizer efficacy or adaptive safety.
    """
    for name in (corpus_name, run_name):
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError("Corpus and run names must be single directory names.")

    if config.protocol != 'isolated':
        raise ValueError("Identity verification currently requires isolated clean history.")
    if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
        raise ValueError("`max_samples` must be a positive integer.")
    if run_name == corpus_name:
        raise ValueError("Use a new run name to preserve historical corpus reports.")

    root = Path(config.artifact_dir) / corpus_name
    output = Path(config.evaluation.output_dir) / run_name
    logs = Path(config.evaluation.logging_dir) / run_name
    if output.resolve() == logs.resolve():
        raise ValueError("Log and result directories must be distinct.")
    if output.exists() or logs.exists():
        raise FileExistsError("Verification run already exists; use a new run name.")
    if any(path.resolve() == root.resolve() or root.resolve() in path.resolve().parents for path in (output, logs)):
        raise ValueError("Verification reports must stay outside the saved corpus.")

    source, partition, inference, transform = _setup(config)
    replay = AdversarialReplayDataset(inference.dataset, root, source['checkpoint_sha256'])
    scenes = {scene['token'] for scene in partition[f'{config.evaluation.subset}_scenes']}
    expected_tokens = [
        token for token in inference.dataset.sample_tokens
        if inference.dataset.samples[token]['scene_token'] in scenes
    ]
    if replay.manifest['sample_tokens'] != expected_tokens:
        raise ValueError("Replay corpus must cover the complete frozen subset in chronological order.")

    saved = _normalized_config(replay.manifest['provenance']['config'])
    current = _normalized_config(asdict(config))
    for key in ('device', 'cpu_threads', 'dataroot', 'output_dir', 'logging_dir'):
        saved['evaluation'][key] = current['evaluation'][key]

    if saved != current or replay.manifest['provenance']['contract_sha256'] != source['contract_sha256']:
        raise ValueError("Frozen configuration or detector contract differs from the corpus.")
    if not replay.records or replay.records[0]['previous_sample_token']:
        raise ValueError("Identity replay must start at a scene boundary.")

    count = len(replay) if max_samples is None else min(max_samples, len(replay))
    tokens = [record['sample_token'] for record in replay.records[:count]]
    output.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=False)
    project = Path(__file__).resolve().parents[2]
    files = sorted((project / 'src').rglob('*.py')) + [project / 'scripts/evaluate_robustness.py']
    _write_json(
        logs / 'source.json',
        {
            'checkpoint_sha256': source['checkpoint_sha256'],
            'contract_sha256': source['contract_sha256'],
            'corpus_manifest_sha256': artifact_sha256(root / 'manifest.json'),
            'records_sha256': replay.manifest['records_sha256'],
            'source_sha256': {str(path.relative_to(project)): artifact_sha256(path) for path in files}
        }
    )
    _write_json(
        logs / 'config.json',
        {
            'config': asdict(config),
            'corpus_name': corpus_name,
            'processor': 'identity',
            'max_samples': max_samples,
            'sample_tokens': tokens,
            'python': platform.python_version(),
            'torch': str(torch.__version__),
            'cuda': torch.version.cuda,
            'precision': 'fp32',
            'cpu_threads': torch.get_num_threads(),
            'matmul_precision': torch.get_float32_matmul_precision(),
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32
        }
    )
    reference_arms = ('clean', 'random_noise', 'pgd')
    arms = (*reference_arms, 'sanitized_clean', 'sanitized_pgd')
    states = {arm: TemporalBEVState() for arm in arms}
    metrics = {arm: NuScenesDetectionMetrics() for arm in arms}
    recorded_metrics = {arm: NuScenesDetectionMetrics() for arm in reference_arms}
    processor = IdentityObservationProcessor()
    device = torch.device(config.evaluation.device)
    started = time.perf_counter()
    completed = 0
    _write_json(logs / 'status.json', {'status': 'running', 'expected_samples': count, 'completed_samples': 0})
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            for position, record in enumerate(replay.records[:count]):
                clean = inference.dataset[replay.indices[position]]
                batch = move_batch_to_device(bevformer_collate_fn([clean], inference.data_config), device)
                rgb = batch['images'][:, -1]
                observations = {
                    arm: replay_adversarial_observation(root, clean, record, arm)['images'].to(device)
                    for arm in ('random_noise', 'pgd')
                }
                observations['clean'] = rgb
                candidates = {}
                predictions = {}
                for arm in arms:
                    base = arm.removeprefix('sanitized_')
                    value = observations[base]
                    if arm.startswith('sanitized_'):
                        processed = _process_observation(processor, value, batch)
                        if processed.update_memory is not True:
                            raise ValueError("Identity processing must allow memory updates.")

                        torch.testing.assert_close(processed.images, value, rtol=0, atol=0)
                        value = processed.images

                    candidate = _candidate(inference.model, states[arm], batch, value, transform)
                    decoded = inference.model.detection_head.decode(candidate.output)[0]
                    candidates[arm], predictions[arm] = candidate, decoded
                    if arm.startswith('sanitized_'):
                        reference = candidates[base]
                        for key in ('class_logits', 'box_predictions'):
                            torch.testing.assert_close(candidate.output[key], reference.output[key], rtol=0, atol=0)

                        torch.testing.assert_close(candidate.bev, reference.bev, rtol=0, atol=0)
                        torch.testing.assert_close(candidate.pose, reference.pose, rtol=0, atol=0)
                        torch.testing.assert_close(decoded, predictions[base], rtol=0, atol=0)
                    else:
                        expected = _prediction_tensors(record['predictions'][arm])
                        for key in ('boxes', 'labels', 'scores', 'query_indices'):
                            torch.testing.assert_close(decoded[key].cpu(), expected[key], rtol=1e-5, atol=1e-6)

                        recorded_metrics[arm].update(
                            [record['sample_token']],
                            [expected],
                            [_prediction_tensors(record['targets'])]
                        )

                    metrics[arm].update(batch['sample_tokens'], [decoded], batch['targets'])
                    _commit_observation(
                        inference.model,
                        states[arm],
                        candidate,
                        batch,
                        rgb,
                        transform,
                        'isolated',
                        base
                    )
                    torch.testing.assert_close(states[arm].bev, states['clean'].bev, rtol=0, atol=0)
                    torch.testing.assert_close(states[arm].pose, states['clean'].pose, rtol=0, atol=0)
                    for key in ('scene', 'token', 'timestamp', 'finished_scenes'):
                        if getattr(states[arm], key) != getattr(states['clean'], key):
                            raise AssertionError("Identity arms have different temporal positions.")

                completed = position + 1
                elapsed = time.perf_counter() - started
                _write_json(
                    logs / 'status.json',
                    {
                        'status': 'running',
                        'expected_samples': count,
                        'completed_samples': completed,
                        'runtime_seconds': elapsed,
                        'estimated_remaining_seconds': elapsed / completed * (count - completed)
                    }
                )
                if completed == 1 or completed % 10 == 0 or completed == count:
                    print(f"Identity and control replay: {completed}/{count} frames ({elapsed:.1f}s)", flush=True)

        results = {arm: metric.compute() for arm, metric in metrics.items()}
        for base in ('clean', 'pgd'):
            if results[base] != results['sanitized_' + base]:
                raise AssertionError("Identity processing changed paired metrics.")

        for base in reference_arms:
            if _json_payload(results[base]) != _json_payload(recorded_metrics[base].compute()):
                raise AssertionError("Current replay metrics differ from saved predictions.")

        historical_metrics_sha256 = None
        if count == len(replay):
            historical_root = Path(replay.manifest['provenance']['config']['evaluation']['output_dir']) / corpus_name
            historical_metrics = historical_root / 'metrics.json'
            historical = json.loads(historical_metrics.read_text(encoding='utf-8'))
            for base in reference_arms:
                if _json_payload(results[base]) != _json_payload(historical['arms'][base]):
                    raise AssertionError("Full replay metrics differ from the original corpus report.")

            historical_metrics_sha256 = artifact_sha256(historical_metrics)

        destination = output / 'identity_verification.json'
        _write_json(
            destination,
            {
                'status': 'complete',
                'processor': 'identity',
                'protocol': 'isolated',
                'uses_lidar': False,
                'checkpoint_sha256': source['checkpoint_sha256'],
                'records_sha256': replay.manifest['records_sha256'],
                'source_metadata_sha256': artifact_sha256(logs / 'source.json'),
                'config_metadata_sha256': artifact_sha256(logs / 'config.json'),
                'historical_metrics_sha256': historical_metrics_sha256,
                'num_samples': count,
                'corpus_samples': len(replay),
                'full_corpus': count == len(replay),
                'sample_tokens': tokens,
                'identity_pixels_predictions_state_metrics_exact': True,
                'saved_clean_pgd_predictions_verified': True,
                'saved_clean_pgd_metrics_match_exactly': True,
                'verified_prediction_arms': list(reference_arms),
                'saved_metrics_match_exactly': True,
                'arms': results,
                'runtime_seconds': time.perf_counter() - started,
                'metric_scope': "Paired local diagnostics; identity is not a sanitization defense."
            }
        )
    except Exception as error:
        _write_json(
            logs / 'status.json',
            {'status': 'failed', 'completed_samples': completed, 'error': str(error)}
        )
        raise

    _write_json(logs / 'status.json', {'status': 'complete', 'completed_samples': completed})
    return destination
