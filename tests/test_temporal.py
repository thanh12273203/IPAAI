from typing import Any, Dict

import pytest

import torch
from torch import Tensor, nn

from src.configs import ModelConfig
from src.engine.temporal import temporal_detection_forward
from src.loss import DetectionLoss
from src.models import BEVFormer
from src.utils.data import move_batch_to_device


def _batch() -> Dict[str, Any]:
    transforms = torch.eye(4).repeat(1, 2, 6, 1, 1)
    transforms[..., 2, 3] = 10
    return {
        'images': torch.randn(1, 2, 6, 3, 64, 64, requires_grad=True),
        'camera_from_ego': transforms,
        'camera_intrinsics': torch.tensor([[20., 0., 32.], [0., 20., 32.], [0., 0., 1.]]).repeat(1, 2, 6, 1, 1),
        'ego_to_global': torch.eye(4).repeat(1, 2, 1, 1),
        'previous_valid_mask': torch.tensor([[False, True]]),
        'targets': [{
            'labels': torch.tensor([0]),
            'encoded_boxes': torch.tensor([[0.5, 0.5, 0.5, 0., 0., 0., 0., 1.]]),
            'boxes': torch.tensor([[0., 0., -1., 1., 1., 1., 0.]])
        }]
    }


def test_history_has_no_gradient_and_preserves_frozen_batch_norm() -> None:
    torch.manual_seed(5)
    model = BEVFormer(ModelConfig(model_dim=16, bev_shape=(4, 4), num_object_queries=4, num_decoder_layers=1, ffn_dim=32, decoder_ffn_dim=32, freeze_batch_norm=True, encoder_dropout=0., decoder_dropout=0.))
    batch = _batch()
    model.train()
    before = model.image_encoder.backbone.bn1.running_mean.clone()
    output = temporal_detection_forward(model, batch)
    assert model.training
    DetectionLoss()(output, batch['targets'])['loss'].backward()
    assert batch['images'].grad[:, 0].count_nonzero() == 0
    assert batch['images'].grad[:, 1].abs().sum() > 0
    torch.testing.assert_close(model.image_encoder.backbone.bn1.running_mean, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable.')
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_temporal_autocast_preserves_dtype_gradients_and_batch_norm(dtype: torch.dtype) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('BF16 unavailable.')

    torch.manual_seed(5)
    model = BEVFormer(
        ModelConfig(
            model_dim=16,
            bev_shape=(4, 4),
            num_object_queries=4,
            num_decoder_layers=1,
            ffn_dim=32,
            decoder_ffn_dim=32,
            freeze_batch_norm=False,
            encoder_dropout=0.,
            decoder_dropout=0.
        )
    ).cuda().train()
    batch = move_batch_to_device(_batch(), 'cuda')
    batch['images'] = batch['images'].detach().requires_grad_()
    observed = []

    def record(module: nn.Module, inputs: Any, output: Tensor) -> None:
        observed.append((output.dtype, output.requires_grad))

    handle = model.image_encoder.backbone.conv1.register_forward_hook(record)
    try:
        with torch.autocast('cuda', dtype=dtype):
            output = temporal_detection_forward(model, batch)
            loss = DetectionLoss()(output, batch['targets'])['loss']

        loss.backward()
    finally:
        handle.remove()

    assert observed == [(dtype, False), (dtype, True)]
    assert model.training
    for module in model.image_encoder.backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert module.num_batches_tracked.item() == 1

    assert batch['images'].grad[:, 0].count_nonzero() == 0
    assert batch['images'].grad[:, 1].abs().sum() > 0
    for component in (model.image_encoder.backbone, model.image_encoder.fpn, model.bev_encoder, model.detection_head):
        gradients = [parameter.grad for parameter in component.parameters() if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(gradient.count_nonzero() > 0 for gradient in gradients)
