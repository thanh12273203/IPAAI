from typing import Callable

import pytest

import torch

from src.models import MultiScaleDeformableAttention


@pytest.fixture
def identity_attention() -> Callable[[MultiScaleDeformableAttention], None]:
    def initialize(module: MultiScaleDeformableAttention) -> None:
        with torch.no_grad():
            for projection in (module.value_proj, module.output_proj):
                projection.weight.copy_(torch.eye(module.model_dim))
                projection.bias.zero_()

            module.sampling_offsets.weight.zero_()
            module.sampling_offsets.bias.zero_()
            module.attention_weights.weight.zero_()
            module.attention_weights.bias.zero_()

    return initialize
