from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from chiller_rl.models.atari_cnn import MsPacmanCNN


def _make_obs_space(n_stack: int) -> Any:
    import gymnasium as gym

    return gym.spaces.Box(0, 255, (n_stack, 84, 84), np.uint8)


@pytest.mark.unit
def test_output_shape_n_stack_4() -> None:
    """CNN produces (batch=2, 512) features for standard (4, 84, 84) input."""
    obs_space = _make_obs_space(4)
    cnn = MsPacmanCNN(obs_space, features_dim=512)
    x = torch.zeros(2, 4, 84, 84)
    out = cnn(x)
    assert out.shape == (2, 512)


@pytest.mark.unit
@pytest.mark.parametrize("n_stack", [1, 4, 8])
def test_variable_channels(n_stack: int) -> None:
    """CNN adapts in_channels to n_stack without errors."""
    obs_space = _make_obs_space(n_stack)
    cnn = MsPacmanCNN(obs_space)
    x = torch.zeros(1, n_stack, 84, 84)
    out = cnn(x)
    assert out.shape == (1, 512)


@pytest.mark.unit
def test_custom_features_dim() -> None:
    """CNN respects a non-default features_dim."""
    obs_space = _make_obs_space(4)
    cnn = MsPacmanCNN(obs_space, features_dim=256)
    x = torch.zeros(1, 4, 84, 84)
    assert cnn(x).shape == (1, 256)
