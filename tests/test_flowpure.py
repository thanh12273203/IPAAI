from typing import Iterator

import pytest

import torch
from torch import Tensor, nn

from src.loss import flow_matching_loss, gaussian_flow_path
from src.configs import FlowPureModelConfig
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


@pytest.mark.parametrize('steps', [1, 10])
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
