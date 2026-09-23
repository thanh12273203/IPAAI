import random

import numpy as np

import torch

from src.utils import set_seed


def test_seed_repeats_sequences_and_separates_strict_determinism() -> None:
    strict = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic
    benchmark = torch.backends.cudnn.benchmark
    try:
        set_seed(7, deterministic=False)
        expected = (random.random(), np.random.random(), torch.rand(3))
        set_seed(7, deterministic=False)
        assert random.random() == expected[0]
        assert np.random.random() == expected[1]
        torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)
        assert not torch.are_deterministic_algorithms_enabled()
        set_seed(7)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(strict, warn_only=warn)
        torch.backends.cudnn.deterministic = cudnn
        torch.backends.cudnn.benchmark = benchmark
