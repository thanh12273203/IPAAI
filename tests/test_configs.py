import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Type

import pytest

from src.configs import DataConfig, LossConfig, ModelConfig
from src.configs.serialization import JsonConfig


@pytest.mark.parametrize(
    'config',
    [
        ModelConfig(model_dim=256, freeze_batch_norm=True),
        ModelConfig(model_dim=8, num_attention_heads=2, bev_shape=(3, 4), attention_chunk_size=5),
        ModelConfig(model_dim=8, bev_shape=(2, 2), ffn_dim=16, encoder_dropout=0., use_camera_embeddings=True, use_level_embeddings=True, use_can_bus_embedding=True),
        ModelConfig(model_dim=8, bev_shape=(2, 2), ffn_dim=16, encoder_dropout=0., use_camera_embeddings=False, use_level_embeddings=False, use_can_bus_embedding=False),
        ModelConfig(model_dim=16, bev_shape=(4, 5), num_object_queries=7, num_decoder_layers=2, decoder_ffn_dim=32, decoder_dropout=0.)
    ],
    ids=['backbone', 'attention', 'embeddings-enabled', 'embeddings-disabled', 'decoder']
)
def test_model_config_roundtrip(config: ModelConfig, tmp_path: Path) -> None:
    path = tmp_path / 'model.json'
    config.save(path)
    assert path.read_text() == json.dumps(asdict(config), indent=2) + '\n'
    restored = ModelConfig.load(path)
    assert type(restored) is ModelConfig
    assert restored == config


@pytest.mark.parametrize(
    ('config_type', 'invalid'),
    [
        (DataConfig, {'image_size': [0, 800]}),
        (ModelConfig, {'model_dim': 0}),
        (LossConfig, {'focal_alpha': 2.})
    ]
)
def test_loaded_config_runs_validation(
    config_type: Type[JsonConfig],
    invalid: Dict[str, Any],
    tmp_path: Path
) -> None:
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError):
        config_type.load(path)
