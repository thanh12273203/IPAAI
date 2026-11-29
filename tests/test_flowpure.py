import csv
import json
from pathlib import Path
from typing import Iterator

import matplotlib
matplotlib.use('Agg')
import pytest

import torch
from torch import Tensor, nn

from src.configs import FlowPureModelConfig
from src.loss import flow_matching_loss, gaussian_flow_path
from src.models import DDPMPlusPlus, FlowVelocityUNet, GaussianFlowPure, build_flow_velocity_model
from src.models.flowpure import _DDPMAttention


@pytest.fixture(autouse=True)
def cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class _AffineVelocity(nn.Module):
    def __init__(self, scale: float = 0., bias: float = 0.) -> None:
        super().__init__()
        self.scale = scale
        self.bias = bias
        self.times = []

    def forward(self, time: Tensor, images: Tensor) -> Tensor:
        self.times.append(time.detach().clone())
        return self.scale * images + self.bias


def test_gaussian_path_endpoints_direction_and_loss() -> None:
    clean = torch.tensor([0., 0.5, 1.]).view(3, 1, 1, 1).expand(3, 3, 2, 4).clone()
    noise = torch.full_like(clean, -4.)
    times = torch.tensor([0., 0.5, 1.])
    state, velocity = gaussian_flow_path(clean, times, noise)
    torch.testing.assert_close(state[:, 0, 0, 0], torch.tensor([-1.2, -0.1, 1.]))
    torch.testing.assert_close(velocity, torch.full_like(clean, 1.2))
    next_state, _ = gaussian_flow_path(clean, torch.full((3,), 0.51), noise)
    prev_state, _ = gaussian_flow_path(clean, torch.full((3,), 0.49), noise)
    torch.testing.assert_close((next_state - prev_state) / 0.02, velocity, rtol=1e-5, atol=1e-5)
    assert flow_matching_loss(velocity, velocity).item() == 0
    torch.testing.assert_close(flow_matching_loss(-velocity, velocity), torch.tensor(5.76))


def test_unet_padding_training_and_camera_batch_independence() -> None:
    torch.manual_seed(7)
    model = FlowVelocityUNet(width=8, blocks_per_scale=1)
    padded_shapes = []
    hook = model.input_projection.register_forward_pre_hook(
        lambda module, args: padded_shapes.append(args[0].shape)
    )
    with torch.no_grad():
        full_size = model(0.5, torch.zeros(1, 3, 450, 800))

    hook.remove()
    assert padded_shapes == [torch.Size([1, 3, 456, 800])]
    assert full_size.shape == (1, 3, 450, 800)
    assert torch.isfinite(full_size).all()

    clean = torch.rand(2, 3, 13, 21)
    times = torch.tensor([0.2, 0.7])
    state, target = gaussian_flow_path(clean, times, torch.randn_like(clean))
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        prediction = model(times, state)
        loss = flow_matching_loss(prediction, target)

    assert prediction.dtype == loss.dtype == torch.float32
    assert prediction.shape == target.shape == clean.shape
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.time_mlp[0].weight.grad.abs().sum() > 0
    with torch.no_grad():
        separate = torch.cat([model(times[index:index + 1], state[index:index + 1]) for index in range(2)])

    torch.testing.assert_close(prediction, separate, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize('steps', [1, 2, 5, 10])
def test_euler_integrates_exact_interval_and_keeps_noisy_endpoint(steps: int) -> None:
    field = _AffineVelocity(bias=-1.)
    purifier = GaussianFlowPure(field, steps=steps)
    images = torch.full((1, 3, 2, 3), 0.9)
    result = purifier(images, noise=torch.full_like(images, 2.))
    # Start at 1.2 without clamping, then travel for exactly 0.5 units of time.
    torch.testing.assert_close(result.images, torch.full_like(images, 0.7))
    assert result.clipped_fraction.item() == 0
    torch.testing.assert_close(torch.cat(field.times), torch.linspace(0.5, 1, steps + 1)[:-1])


def test_only_final_state_is_clipped_and_reports_fraction() -> None:
    class ReturningVelocity(nn.Module):
        def forward(self, time: Tensor, images: Tensor) -> Tensor:
            direction = torch.where(time < 0.75, 3., -3.)[:, None, None, None]
            return direction.expand_as(images)

    images = torch.full((1, 3, 2, 3), 0.9)
    result = GaussianFlowPure(ReturningVelocity())(images, noise=torch.zeros_like(images))
    torch.testing.assert_close(result.images, images)
    assert result.clipped_fraction.item() == 0

    images = torch.full((1, 3, 2, 3), 0.5, requires_grad=True)
    noise = torch.tensor([-10., 0., 10.]).view(1, 3, 1, 1).expand_as(images)
    result = GaussianFlowPure(_AffineVelocity())(images, noise=noise)
    torch.testing.assert_close(result.images[:, :, 0, 0], torch.tensor([[0., 0.5, 1.]]))
    torch.testing.assert_close(result.clipped_fraction, torch.tensor([2 / 3]))
    result.images.sum().backward()
    torch.testing.assert_close(images.grad[:, :, 0, 0], torch.tensor([[0., 1., 0.]]))


def test_fixed_noise_gradients_include_every_euler_step() -> None:
    images = torch.full((1, 3, 2, 3), 0.3, requires_grad=True)
    purifier = GaussianFlowPure(_AffineVelocity(scale=0.2))
    noise = torch.full_like(images, 0.1)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        result = purifier(images, noise=noise)

    multiplier = (1 + 0.2 * 0.05) ** 10
    torch.testing.assert_close(result.images, (images + 0.15 * noise) * multiplier)
    gradient, = torch.autograd.grad(result.images.sum(), images)
    torch.testing.assert_close(gradient, torch.full_like(images, multiplier))
    assert result.images.dtype == torch.float32


def test_unet_purification_gradient_matches_finite_difference() -> None:
    torch.manual_seed(12)
    model = FlowVelocityUNet(width=8, blocks_per_scale=1).eval()
    with torch.no_grad():
        model.output_projection.weight.mul_(0.01)
        model.output_projection.bias.zero_()

    model.requires_grad_(False)
    purifier = GaussianFlowPure(model)
    images = torch.full((1, 3, 9, 13), 0.5, requires_grad=True)
    noise = torch.randn_like(images) * 0.1
    direction = torch.randn_like(images)
    weights = torch.randn_like(images)
    value = (purifier(images, noise=noise).images * weights).sum()
    gradient, = torch.autograd.grad(value, images)
    epsilon = 0.001
    with torch.no_grad():
        plus = (purifier(images + epsilon * direction, noise=noise).images * weights).sum()
        minus = (purifier(images - epsilon * direction, noise=noise).images * weights).sum()

    torch.testing.assert_close(
        (gradient * direction).sum(),
        (plus - minus) / (2 * epsilon),
        rtol=2e-3,
        atol=2e-3
    )
    assert all(parameter.grad is None for parameter in model.parameters())


def test_local_generator_replays_without_changing_global_rng() -> None:
    images = torch.full((2, 3, 3, 5), 0.5)
    purifier = GaussianFlowPure(_AffineVelocity())
    global_state = torch.random.get_rng_state().clone()
    first = purifier(images, generator=torch.Generator().manual_seed(42))
    replay = purifier(images, generator=torch.Generator().manual_seed(42))
    other = purifier(images, generator=torch.Generator().manual_seed(43))
    assert torch.equal(first.images, replay.images)
    assert not torch.equal(first.images, other.images)
    assert torch.equal(global_state, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="local generator"):
        purifier(images)


def test_zero_sigma_is_exact_identity_without_network_or_rng() -> None:
    field = _AffineVelocity(bias=float('nan'))
    images = torch.tensor([0., 0.5, 1.]).view(1, 3, 1, 1).requires_grad_()
    generator = torch.Generator().manual_seed(4)
    before = generator.get_state().clone()
    result = GaussianFlowPure(field, sigma=0)(images, generator=generator)
    assert torch.equal(images, result.images)
    assert torch.equal(before, generator.get_state())
    assert field.times == []
    gradient, = torch.autograd.grad(result.images.sum(), images)
    assert torch.equal(gradient, torch.ones_like(images))


@pytest.mark.parametrize('sigma_max,sigma,steps', [(0., 0., 10), (0.3, 0.4, 10), (0.3, -0.1, 10), (0.3, 0.15, 0)])
def test_invalid_noise_and_interval_settings_fail(sigma_max: float, sigma: float, steps: int) -> None:
    with pytest.raises(ValueError):
        GaussianFlowPure(_AffineVelocity(), sigma_max=sigma_max, sigma=sigma, steps=steps)


def test_nonfinite_velocity_and_mismatched_loss_fail() -> None:
    images = torch.full((2, 3, 2, 4), 0.5)
    with pytest.raises(ValueError, match="finite"):
        GaussianFlowPure(_AffineVelocity(bias=float('inf')))(images, noise=torch.zeros_like(images))
    with pytest.raises(ValueError, match="shape"):
        flow_matching_loss(images, images[:1])



def test_six_camera_processor_pairs_noise_and_preserves_gradients() -> None:
    from dataclasses import fields, replace

    from src.engine import FlowPureObservationProcessor, InferenceObservation

    images = torch.full((1, 6, 3, 4, 5), 0.5, requires_grad=True)
    observation = InferenceObservation(
        images,
        torch.eye(3).expand(1, 6, 3, 3),
        torch.eye(4).expand(1, 6, 4, 4),
        torch.eye(4).unsqueeze(0),
        'sample-a'
    )
    assert {item.name for item in fields(observation)} == {
        'images', 'camera_intrinsics', 'camera_from_ego', 'ego_to_global', 'sample_token'
    }
    purifier = GaussianFlowPure(_AffineVelocity(scale=0.1))
    cudnn_enabled = torch.backends.cudnn.enabled
    observed_backends = []
    hook = purifier.velocity_model.register_forward_pre_hook(
        lambda module, args: observed_backends.append((torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32))
    )
    full = FlowPureObservationProcessor(purifier, seed=42, camera_batch_size=6)
    micro = FlowPureObservationProcessor(purifier, seed=42, camera_batch_size=1)
    rng = torch.get_rng_state().clone()
    torch.testing.assert_close(full(observation).images, micro(observation).images, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    noise = full.noise(images, 'sample-a')
    assert not torch.equal(noise[:, 0], noise[:, 1])
    assert not torch.equal(noise, full.noise(images, 'sample-b'))
    assert not torch.equal(noise, FlowPureObservationProcessor(purifier, seed=43).noise(images, 'sample-a'))
    torch.testing.assert_close(noise, full.noise(images + 0.01, 'sample-a'), rtol=0, atol=0)
    result = full(observation)
    hook.remove()
    assert observed_backends and all(value == (cudnn_enabled, False) for value in observed_backends)
    assert torch.backends.cudnn.enabled == cudnn_enabled
    gradient = torch.autograd.grad(result.images.sum(), images)[0]
    assert torch.isfinite(gradient).all() and gradient.sum() > 0
    assert len(result.diagnostics['clipped_fraction_by_camera']) == 6
    with pytest.raises(ValueError, match='sample token'):
        full(replace(observation, sample_token=''))

def test_ddpmpp_attention_matches_dense_outputs_and_gradients() -> None:
    torch.manual_seed(13)
    attention = _DDPMAttention(8, chunk_size=5)
    nn.init.normal_(attention.output.weight, std=0.1)
    image = torch.randn(2, 8, 3, 7, requires_grad=True)
    actual = attention(image)
    query, key, value = attention.qkv(attention.norm(image)).flatten(2).chunk(3, dim=1)
    weights = torch.softmax(query.transpose(1, 2) @ key / 8 ** 0.5, dim=-1)
    attended = (weights @ value.transpose(1, 2)).transpose(1, 2).reshape_as(image)
    expected = (image + attention.output(attended)) / 2 ** 0.5
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    variables = [image, *attention.parameters()]
    actual_gradients = torch.autograd.grad(actual.square().mean(), variables)
    expected_gradients = torch.autograd.grad(expected.square().mean(), variables)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-4, atol=1e-6)

    with pytest.raises(ValueError, match='4096 tokens'):
        attention(torch.zeros(1, 8, 65, 65))


def test_ddpmpp_padding_conditioning_training_and_purifier_gradients() -> None:
    torch.manual_seed(17)
    model = DDPMPlusPlus(
        width=8,
        channel_multipliers=(1, 2, 2, 4, 4),
        blocks_per_scale=1,
        dropout=0.
    )
    shapes = []
    hook = model.input_projection.register_forward_pre_hook(lambda module, args: shapes.append(args[0].shape))
    with torch.no_grad():
        result = model(0.5, torch.zeros(1, 3, 450, 800))

    hook.remove()
    assert shapes == [torch.Size([1, 3, 464, 800])]
    assert result.shape == (1, 3, 450, 800) and torch.isfinite(result).all()
    clean = torch.rand(2, 3, 17, 25)
    time = torch.tensor([0.2, 0.8])
    state, target = gaussian_flow_path(clean, time, torch.randn_like(clean))
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        velocity = model(time, state)
        loss = flow_matching_loss(velocity, target)

    assert velocity.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    original = model.output_projection.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(original, model.output_projection.weight)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        paired = model(time, state)
        separate = torch.cat([model(time[i:i + 1], state[i:i + 1]) for i in range(2)])
        torch.testing.assert_close(paired, separate, rtol=1e-4, atol=1e-6)
        assert not torch.equal(model(0.1, state), model(0.9, state))

    images = torch.full((1, 3, 17, 25), 0.5, requires_grad=True)
    purifier = GaussianFlowPure(model, sigma=0.05, steps=2)
    output = purifier(images, noise=torch.zeros_like(images)).images
    gradient, = torch.autograd.grad(output.square().mean(), images)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_flow_model_selection_preserves_compact_initialization() -> None:
    torch.manual_seed(42)
    original = FlowVelocityUNet(width=8, channel_multipliers=(1, 2), blocks_per_scale=1)
    torch.manual_seed(42)
    selected = build_flow_velocity_model(FlowPureModelConfig(width=8, channel_multipliers=(1, 2), blocks_per_scale=1))
    for key, value in original.state_dict().items():
        assert torch.equal(value, selected.state_dict()[key])

    with pytest.raises(ValueError, match='architecture'):
        FlowPureModelConfig(architecture='typo')
    with pytest.raises(ValueError, match='require the DDPM'):
        FlowPureModelConfig(attention_levels=(0,))
    with pytest.raises(ValueError, match='scale indices'):
        FlowPureModelConfig(architecture='ddpmpp', attention_levels=(9,))


def test_euler_step_counts_use_exact_time_grids_and_pair_noise_across_settings() -> None:
    from src.engine import FlowPureObservationProcessor, flowpure_run_name

    class TimeDependentVelocity(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.times = []

        def forward(self, time: Tensor, images: Tensor) -> Tensor:
            self.times.append(time.detach().clone())
            return -time.view(-1, 1, 1, 1) * images

    images = torch.full((1, 6, 3, 4, 5), 0.5)
    sigmas = (0.025, 0.05, 0.1, 0.2)
    step_counts = (2, 5, 10)
    names = set()
    baseline_noise = None
    outputs_by_steps = {}
    for sigma in sigmas:
        for steps in step_counts:
            field = TimeDependentVelocity()
            purifier = GaussianFlowPure(field, sigma_max=0.3, sigma=sigma, steps=steps)
            processor = FlowPureObservationProcessor(purifier, seed=42, camera_batch_size=4)
            noise = processor.noise(images, 'sample-shared')
            if baseline_noise is None:
                baseline_noise = noise
            else:
                torch.testing.assert_close(noise, baseline_noise, rtol=0, atol=0)

            result = purifier(images[0, :1], noise=noise[0, :1])
            expected_times = torch.linspace(1 - sigma / 0.3, 1, steps + 1)[:-1]
            assert len(field.times) == steps
            torch.testing.assert_close(torch.cat(field.times), expected_times, rtol=1e-6, atol=1e-6)
            if sigma == 0.2:
                outputs_by_steps[steps] = result.images

            for seed in (42, 43, 44):
                names.add(flowpure_run_name('eval', sigma, steps, seed))

    assert len(names) == len(sigmas) * len(step_counts) * 3
    assert not torch.equal(outputs_by_steps[2], outputs_by_steps[5])
    assert not torch.equal(outputs_by_steps[5], outputs_by_steps[10])
    with pytest.raises(ValueError, match='steps'):
        flowpure_run_name('eval', 0.05, 0, 42)


def test_flowpure_summary_comparison_and_report_group_by_steps(tmp_path: Path) -> None:
    from src.engine import build_flowpure_comparison, summarize_flowpure_evaluations
    from src.utils.viz import export_flowpure_report

    def write_report(path: Path, sigma: float, steps: int, seed: int, sanitized_pgd_map: float) -> Path:
        clean_map = 0.28
        pgd_map = 0.10
        sanitized_clean_map = 0.27 - 0.01 * sigma
        ref_per_class = {
            'car': {'AP': 0.45, 'mATE': 0.7, 'mASE': 0.25, 'mAOE': 0.4},
            'pedestrian': {'AP': 0.35, 'mATE': 0.8, 'mASE': 0.3, 'mAOE': 0.5}
        }
        sanitized_per_class = {
            'car': {'AP': sanitized_pgd_map, 'mATE': 0.7, 'mASE': 0.25, 'mAOE': 0.4},
            'pedestrian': {'AP': sanitized_pgd_map * 0.8, 'mATE': 0.8, 'mASE': 0.3, 'mAOE': 0.5}
        }
        arms = {
            'clean': {'mAP': clean_map, 'mATE': 0.75, 'mASE': 0.27, 'mAOE': 0.5, 'per_class': ref_per_class},
            'random_noise': {'mAP': 0.275, 'mATE': 0.76, 'mASE': 0.27, 'mAOE': 0.5, 'per_class': ref_per_class},
            'pgd': {'mAP': pgd_map, 'mATE': 0.85, 'mASE': 0.30, 'mAOE': 0.6, 'per_class': ref_per_class},
            'sanitized_clean': {'mAP': sanitized_clean_map, 'mATE': 0.77, 'mASE': 0.28, 'mAOE': 0.52, 'per_class': sanitized_per_class},
            'sanitized_pgd': {'mAP': sanitized_pgd_map, 'mATE': 0.79, 'mASE': 0.28, 'mAOE': 0.53, 'per_class': sanitized_per_class}
        }
        payload = {
            'status': 'complete',
            'run_name': f'run-sigma{sigma:g}-steps{steps}-seed{seed}',
            'protocol': 'continuous',
            'history_diagnostic': False,
            'corpus_name': 'pgd-dev',
            'seed': seed,
            'steps': steps,
            'flow_settings': {'sigma_max': 0.3, 'sigma': sigma, 'steps': steps},
            'camera_batch_size': 4,
            'num_samples': 6,
            'sample_tokens': [f'tok-{idx}' for idx in range(6)],
            'provenance': {
                'detector_checkpoint_sha256': 'det-sha',
                'detector_contract_sha256': 'con-sha',
                'purifier_checkpoint_sha256': 'pur-sha',
                'records_sha256': 'rec-sha',
                'manifest_sha256': 'man-sha'
            },
            'saved_predictions_verified': True,
            'saved_metrics_match_exactly': True,
            'arms': arms,
            'paired': {
                'clean_cost_absolute': clean_map - sanitized_clean_map,
                'clean_cost_relative': (clean_map - sanitized_clean_map) / clean_map,
                'recovery_absolute': sanitized_pgd_map - pgd_map,
                'recovery_fraction': (sanitized_pgd_map - pgd_map) / (clean_map - pgd_map)
            },
            'purification_seconds_per_keyframe': {'sanitized_clean': 0.2 * steps, 'sanitized_pgd': 0.2 * steps},
            'detector_seconds_per_keyframe': {arm: 0.4 for arm in arms}
        }
        path.write_text(json.dumps(payload), encoding='utf-8')
        return path

    summaries = []
    step_values = (2, 5, 10)
    sigmas = (0.025, 0.05)
    expected_means = {}
    first_step_reports = {}
    for sigma in sigmas:
        for steps in step_values:
            reports = []
            scores = []
            for seed in (42, 43, 44):
                score = 0.15 + 0.01 * steps + 0.2 * sigma + 0.001 * (seed - 42)
                scores.append(score)
                report_path = write_report(
                    tmp_path / f'r-s{sigma:g}-n{steps}-seed{seed}.json',
                    sigma,
                    steps,
                    seed,
                    score
                )
                reports.append(report_path)

            first_step_reports[(sigma, steps)] = reports
            expected_means[(sigma, steps)] = sum(scores) / len(scores)
            summary_path = summarize_flowpure_evaluations(
                reports,
                tmp_path / f'summary-s{sigma:g}-n{steps}.json'
            )
            summary_data = json.loads(summary_path.read_text(encoding='utf-8'))
            assert summary_data['steps'] == steps
            assert summary_data['sigma'] == sigma
            assert summary_data['flow_settings'] == {'sigma_max': 0.3, 'sigma': sigma, 'steps': steps}
            summaries.append(summary_path)

    # Mixing step counts in a single replicate summary must fail.
    with pytest.raises(ValueError, match='step counts'):
        summarize_flowpure_evaluations(
            [first_step_reports[(0.025, 2)][0], first_step_reports[(0.025, 5)][1]],
            tmp_path / 'mixed-steps-summary.json'
        )

    # Duplicate (sigma, steps) entries in a comparison must fail.
    with pytest.raises(ValueError, match='Duplicate'):
        build_flowpure_comparison([summaries[0], summaries[0]], tmp_path / 'dup-comparison.json')

    comparison_path = build_flowpure_comparison(
        summaries,
        tmp_path / 'comparison.json',
        selection_note="Development selection pending."
    )
    comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
    assert comparison['steps_evaluated'] == [2, 5, 10]
    assert comparison['sigmas_evaluated'] == [0.025, 0.05]
    assert len(comparison['rows']) == 6

    report_dir = tmp_path / 'exported'
    stats_path = export_flowpure_report(comparison_path, report_dir)
    stats = json.loads(stats_path.read_text(encoding='utf-8'))
    assert stats['steps_evaluated'] == [2, 5, 10]
    assert stats['sigmas_evaluated'] == [0.025, 0.05]
    for (sigma, steps), expected in expected_means.items():
        matching = [
            row for row in stats['aggregate_metrics']
            if row['sigma'] == sigma and row['steps'] == steps and row['arm'] == 'sanitized_pgd' and row['metric'] == 'mAP'
        ]
        assert len(matching) == 1
        assert matching[0]['seed_count'] == 3
        assert matching[0]['mean'] == pytest.approx(expected, rel=1e-9, abs=1e-9)

    with (report_dir / 'aggregate_metrics.csv').open(encoding='utf-8') as stream:
        csv_rows = list(csv.DictReader(stream))

    assert 'steps' in csv_rows[0]
    assert {int(row['steps']) for row in csv_rows} == {2, 5, 10}
    for name in ('map_vs_sigma', 'cost_vs_recovery', 'per_class_changes', 'localization_errors'):
        assert (report_dir / f'{name}.png').exists()
        assert (report_dir / f'{name}.svg').exists()

    # Corrupting a row's step count in the comparison must fail report export.
    bad = json.loads(comparison_path.read_text(encoding='utf-8'))
    bad['rows'][0]['steps'] = 99
    bad_path = tmp_path / 'bad-steps-comparison.json'
    bad_path.write_text(json.dumps(bad), encoding='utf-8')
    with pytest.raises(ValueError, match='step count'):
        export_flowpure_report(bad_path, tmp_path / 'bad-export')


def test_evaluate_robustness_cli_exposes_flowpure_steps_and_comparison_flags() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, '-m', 'scripts.evaluate_robustness', '--help'],
        capture_output=True,
        text=True,
        timeout=30
    )
    assert result.returncode == 0, result.stderr
    for flag in (
        '--flowpure-sigma',
        '--flowpure-steps',
        '--scenes',
        '--build-comparison',
        '--comparison-path',
        '--benchmark-latency',
        '--latency-path',
        '--select-development',
        '--checkpoint-order',
        '--selection-path'
    ):
        assert flag in result.stdout


def test_controlled_latency_benchmark_measures_mean_p95_without_warmup() -> None:
    from src.engine.flowpure_runtime import _benchmark_preloaded_batches
    from src.utils.data import ImagePreprocessor

    class ToyHead(nn.Module):
        def decode(self, output: dict) -> list:
            return [{'boxes': torch.zeros(0, 7), 'scores': torch.zeros(0), 'labels': torch.zeros(0, dtype=torch.long)}]

    class ToyDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.detection_head = ToyHead()

        def forward(self, images: Tensor, **kwargs: object) -> tuple:
            bev = images.mean(dim=(1, 2, 3, 4), keepdim=True)
            return {'class_logits': bev}, bev

    batches = []
    for index in range(5):
        batches.append({
            'images': torch.full((1, 1, 6, 3, 4, 6), 0.5),
            'camera_intrinsics': torch.eye(3).expand(1, 1, 6, 3, 3),
            'camera_from_ego': torch.eye(4).expand(1, 1, 6, 4, 4),
            'ego_to_global': torch.eye(4).expand(1, 1, 4, 4),
            'sample_tokens': [f'tok-{index}'],
            'scene_tokens': ['scene-a'],
            'previous_sample_token': ['' if index == 0 else f'tok-{index - 1}'],
            'timestamps': torch.tensor([[index, index + 1]])
        })

    transform = ImagePreprocessor((4, 6), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    measured = _benchmark_preloaded_batches(
        detector=ToyDetector().eval(),
        transform=transform,
        purifier_builder=lambda sigma, steps: GaussianFlowPure(_AffineVelocity(scale=0.1), sigma_max=0.3, sigma=sigma, steps=steps),
        batches=batches,
        device=torch.device('cpu'),
        sigmas=(0.05, 0.1),
        step_counts=(2, 5),
        camera_batch_size=4,
        warmup_frames=2,
        seed=42
    )
    assert measured['detector_only']['count'] == 3
    assert len(measured['candidates']) == 4
    for entry in measured['candidates']:
        assert entry['purifier_only']['count'] == 3
        assert entry['purifier_plus_detector']['count'] == 3
        assert entry['purifier_only']['p95_ms'] >= entry['purifier_only']['min_seconds'] * 1000.0
        assert entry['purifier_plus_detector']['mean_ms'] >= entry['purifier_only']['mean_ms']


def test_development_selection_applies_thresholds_coalescing_and_tie_breakers(tmp_path: Path) -> None:
    from src.engine import select_flowpure_development_candidate

    def write_latency(path: Path, purifier_sha: str, timing_map: dict) -> Path:
        payload = {
            'schema': 'flowpure_controlled_latency_v1',
            'status': 'complete',
            'provenance': {
                'detector_checkpoint_sha256': 'det-sha',
                'detector_contract_sha256': 'con-sha',
                'purifier_checkpoint_sha256': purifier_sha
            },
            'hardware': {'device': 'cpu', 'device_name': 'cpu'},
            'precision': 'fp32',
            'tf32_enabled': False,
            'camera_batch_size': 4,
            'warmup_frames': 2,
            'measured_frames': 5,
            'scope': {'included': [], 'excluded': []},
            'detector_only': {'mean_ms': 400.0, 'p95_ms': 420.0},
            'candidates': [
                {
                    'sigma': sigma,
                    'steps': steps,
                    'purifier_only': {'mean_seconds': seconds, 'p95_seconds': seconds * 1.1, 'mean_ms': seconds * 1000, 'p95_ms': seconds * 1100},
                    'purifier_plus_detector': {'mean_seconds': seconds + 0.4, 'p95_seconds': seconds + 0.45, 'mean_ms': (seconds + 0.4) * 1000, 'p95_ms': (seconds + 0.45) * 1000}
                }
                for (sigma, steps), seconds in timing_map.items()
            ]
        }
        path.write_text(json.dumps(payload), encoding='utf-8')
        return path

    def write_comparison(path: Path, rows: list) -> Path:
        payload = {
            'status': 'complete',
            'detector_checkpoint_sha256': 'det-sha',
            'checkpoint_sha256': 'ckpt-a',
            'reference_and_sample_identity_verified': True,
            'rows': rows
        }
        path.write_text(json.dumps(payload), encoding='utf-8')
        return path

    # Zero threshold tolerance rejects 0.0500001 clean cost and 0.4999999 recovery;
    # exact tie on mAP and clean cost breaks via controlled latency (> 1 ms diff).
    rows = [
        {'purifier_checkpoint_sha256': 'ckpt-a', 'sigma': 0.025, 'steps': 2, 'purified_clean_mAP': 0.27, 'purified_pgd_mAP': 0.24, 'relative_clean_cost': 0.0500001, 'lost_map_recovery': 0.80, 'summary': 's1'},
        {'purifier_checkpoint_sha256': 'ckpt-a', 'sigma': 0.025, 'steps': 5, 'purified_clean_mAP': 0.27, 'purified_pgd_mAP': 0.24, 'relative_clean_cost': 0.04, 'lost_map_recovery': 0.4999999, 'summary': 's2'},
        {'purifier_checkpoint_sha256': 'ckpt-a', 'sigma': 0.05, 'steps': 10, 'purified_clean_mAP': 0.268, 'purified_pgd_mAP': 0.23, 'relative_clean_cost': 0.045, 'lost_map_recovery': 0.72, 'summary': 's3'},
        {'purifier_checkpoint_sha256': 'ckpt-a', 'sigma': 0.05, 'steps': 5, 'purified_clean_mAP': 0.268, 'purified_pgd_mAP': 0.23, 'relative_clean_cost': 0.045, 'lost_map_recovery': 0.72, 'summary': 's4'}
    ]
    comp_path = write_comparison(tmp_path / 'dev-comp.json', rows)
    lat_path = write_latency(tmp_path / 'lat-a.json', 'ckpt-a', {(0.05, 10): 0.800, (0.05, 5): 0.410})
    with pytest.raises(ValueError, match='Controlled purifier latency'):
        select_flowpure_development_candidate(comp_path, ['ckpt-a', 'ckpt-a'], tmp_path / 'missing-lat.json')

    decision_path = select_flowpure_development_candidate(
        comp_path,
        ['ckpt-a', 'ckpt-a'],
        tmp_path / 'decision.json',
        latency_paths={'ckpt-a': lat_path}
    )
    decision = json.loads(decision_path.read_text(encoding='utf-8'))
    assert decision['status'] == 'selected'
    assert decision['policy']['checkpoint_order_coalesced'] == ['ckpt-a']
    assert decision['num_qualifying'] == 2
    assert decision['tie_break_stage'] == 'controlled_purifier_latency'
    assert decision['selected']['sigma'] == 0.05 and decision['selected']['steps'] == 5

    # Latency within 0.001 s falls back to fixed candidate order (earlier step wins).
    lat_tied = write_latency(tmp_path / 'lat-tied.json', 'ckpt-a', {(0.05, 10): 0.4105, (0.05, 5): 0.410})
    order_decision = json.loads(
        select_flowpure_development_candidate(
            comp_path,
            ['ckpt-a'],
            tmp_path / 'decision-order.json',
            latency_paths={'ckpt-a': lat_tied}
        ).read_text(encoding='utf-8')
    )
    assert order_decision['tie_break_stage'] == 'fixed_candidate_order'
    assert order_decision['selected']['steps'] == 5

    # None qualifying must stop cleanly with status='no_qualifying_candidate'.
    none_comp = write_comparison(tmp_path / 'none-comp.json', rows[:2])
    none_decision = json.loads(
        select_flowpure_development_candidate(none_comp, ['ckpt-a'], tmp_path / 'none-decision.json').read_text(encoding='utf-8')
    )
    assert none_decision['status'] == 'no_qualifying_candidate'
    assert none_decision['selected'] is None


def test_export_report_with_latency_and_detector_curves(tmp_path: Path) -> None:
    from src.engine import build_flowpure_comparison, select_flowpure_development_candidate, summarize_flowpure_evaluations
    from src.utils.viz import export_detector_training_curves, export_flowpure_report

    # Verify grouped tables + accuracy-vs-latency plot with measured latency and selection.
    ref_per_class = {'car': {'AP': 0.45, 'mATE': 0.7, 'mASE': 0.25, 'mAOE': 0.4}}
    summaries = []
    for sigma in (0.025, 0.05):
        for steps in (2, 5, 10):
            reports = []
            for seed in (42, 43, 44):
                pgd_map = 0.20 + 0.004 * steps + 0.4 * sigma + 0.001 * (seed - 42)
                clean_map = 0.275 - 0.1 * sigma
                san_per_class = {'car': {'AP': pgd_map, 'mATE': 0.72, 'mASE': 0.26, 'mAOE': 0.42}}
                payload = {
                    'status': 'complete',
                    'run_name': f'r-{sigma:g}-{steps}-{seed}',
                    'protocol': 'continuous',
                    'history_diagnostic': False,
                    'corpus_name': 'pgd-eval',
                    'seed': seed,
                    'steps': steps,
                    'flow_settings': {'sigma_max': 0.3, 'sigma': sigma, 'steps': steps},
                    'camera_batch_size': 4,
                    'num_samples': 4,
                    'sample_tokens': ['t0', 't1', 't2', 't3'],
                    'provenance': {
                        'detector_checkpoint_sha256': 'det-sha',
                        'detector_contract_sha256': 'con-sha',
                        'purifier_checkpoint_sha256': 'pur-sha',
                        'records_sha256': 'rec-sha',
                        'manifest_sha256': 'man-sha'
                    },
                    'saved_predictions_verified': True,
                    'saved_metrics_match_exactly': True,
                    'arms': {
                        'clean': {'mAP': 0.28, 'mATE': 0.75, 'mASE': 0.27, 'mAOE': 0.5, 'per_class': ref_per_class},
                        'random_noise': {'mAP': 0.275, 'mATE': 0.76, 'mASE': 0.27, 'mAOE': 0.5, 'per_class': ref_per_class},
                        'pgd': {'mAP': 0.10, 'mATE': 0.85, 'mASE': 0.30, 'mAOE': 0.6, 'per_class': ref_per_class},
                        'sanitized_clean': {'mAP': clean_map, 'mATE': 0.76, 'mASE': 0.27, 'mAOE': 0.51, 'per_class': san_per_class},
                        'sanitized_pgd': {'mAP': pgd_map, 'mATE': 0.78, 'mASE': 0.28, 'mAOE': 0.52, 'per_class': san_per_class}
                    },
                    'paired': {
                        'clean_cost_absolute': 0.28 - clean_map,
                        'clean_cost_relative': (0.28 - clean_map) / 0.28,
                        'recovery_absolute': pgd_map - 0.10,
                        'recovery_fraction': (pgd_map - 0.10) / 0.18
                    },
                    'purification_seconds_per_keyframe': {'sanitized_clean': 0.1 * steps, 'sanitized_pgd': 0.1 * steps},
                    'detector_seconds_per_keyframe': {arm: 0.4 for arm in ('clean', 'random_noise', 'pgd', 'sanitized_clean', 'sanitized_pgd')}
                }
                rp = tmp_path / f'rep-{sigma:g}-{steps}-{seed}.json'
                rp.write_text(json.dumps(payload), encoding='utf-8')
                reports.append(rp)

            summaries.append(summarize_flowpure_evaluations(reports, tmp_path / f'sum-{sigma:g}-{steps}.json'))

    comp_path = build_flowpure_comparison(summaries, tmp_path / 'comp.json')
    lat_path = tmp_path / 'latency.json'
    lat_path.write_text(json.dumps({
        'schema': 'flowpure_controlled_latency_v1',
        'status': 'complete',
        'provenance': {
            'detector_checkpoint_sha256': 'det-sha',
            'detector_contract_sha256': 'con-sha',
            'purifier_checkpoint_sha256': 'pur-sha'
        },
        'hardware': {'device': 'cpu', 'device_name': 'cpu'},
        'precision': 'fp32',
        'tf32_enabled': False,
        'camera_batch_size': 4,
        'warmup_frames': 2,
        'measured_frames': 5,
        'scope': {'included': ['transfer'], 'excluded': ['disk_io']},
        'detector_only': {'mean_ms': 400.0, 'p95_ms': 420.0},
        'candidates': [
            {
                'sigma': sigma,
                'steps': steps,
                'purifier_only': {'mean_seconds': 0.08 * steps, 'p95_seconds': 0.09 * steps, 'mean_ms': 80.0 * steps, 'p95_ms': 90.0 * steps},
                'purifier_plus_detector': {'mean_seconds': 0.4 + 0.08 * steps, 'p95_seconds': 0.43 + 0.09 * steps, 'mean_ms': 400.0 + 80.0 * steps, 'p95_ms': 430.0 + 90.0 * steps}
            }
            for sigma in (0.025, 0.05) for steps in (2, 5, 10)
        ]
    }), encoding='utf-8')
    sel_path = select_flowpure_development_candidate(
        comp_path,
        ['pur-sha'],
        tmp_path / 'selection.json',
        latency_paths={'pur-sha': lat_path}
    )
    out_dir = tmp_path / 'report'
    stats_path = export_flowpure_report(comp_path, out_dir, latency_path=lat_path, selection_path=sel_path)
    stats = json.loads(stats_path.read_text(encoding='utf-8'))
    assert stats['selected_setting'] == {'sigma': 0.05, 'steps': 10}
    assert stats['measured_latency']['detector_only_mean_ms'] == 400.0
    assert len(stats['accuracy_vs_latency']) == 6
    assert (out_dir / 'grouped_table.csv').exists()
    md_text = (out_dir / 'grouped_table.md').read_text(encoding='utf-8')
    assert '★' in md_text and 'Purifier ms (2st)' in md_text and 'Purifier+detector ms (10st)' in md_text
    for name in ('accuracy_vs_latency.csv', 'accuracy_vs_latency.png', 'accuracy_vs_latency.svg'):
        assert (out_dir / name).exists()

    # Verify detector training curves export.
    csv_path = tmp_path / 'metrics.csv'
    csv_path.write_text(
        'epoch,step,micro_step,learning_rate,train_loss,train_loss_cls,train_loss_bbox,'
        'val_loss,val_loss_cls,val_loss_bbox,val_mAP,val_mATE,val_mASE,val_mAOE,peak_allocated_mib,peak_reserved_mib\n'
        '1.0,100,100,0.0002,9.0,0.5,1.0,8.5,0.5,0.9,0.12,1.0,0.35,1.0,6000,7000\n'
        '2.0,200,202,0.0001,6.0,0.3,0.7,7.2,0.4,0.8,0.22,0.85,0.28,0.6,6100,7100\n',
        encoding='utf-8'
    )
    curve_dir = tmp_path / 'curves'
    summary_path = export_detector_training_curves(csv_path, curve_dir)
    summary_data = json.loads(summary_path.read_text(encoding='utf-8'))
    assert summary_data['best_val_mAP']['epoch'] == 2
    assert (curve_dir / 'training_curves.png').exists()
    assert (curve_dir / 'training_curves.svg').exists()
