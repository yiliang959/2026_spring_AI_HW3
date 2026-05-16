from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch

from ai_rl.models.atari_cnn import MsPacmanCNN
from ai_rl.models.dueling_head import DuelingCnnPolicy, DuelingQNetwork


def _make_spaces(n_stack: int = 4, n_actions: int = 9):
    obs_space = gym.spaces.Box(0, 255, (n_stack, 84, 84), np.uint8)
    act_space = gym.spaces.Discrete(n_actions)
    return obs_space, act_space


def _make_net(n_stack: int = 4, n_actions: int = 9) -> DuelingQNetwork:
    obs_space, act_space = _make_spaces(n_stack, n_actions)
    fe = MsPacmanCNN(obs_space, features_dim=512)
    return DuelingQNetwork(obs_space, act_space, fe, features_dim=512)


@pytest.mark.unit
def test_output_shape() -> None:
    net = _make_net(n_actions=9)
    obs = torch.zeros(4, 4, 84, 84)
    assert net(obs).shape == (4, 9)


@pytest.mark.unit
@pytest.mark.parametrize("n_actions", [6, 9, 18])
def test_output_shape_various_actions(n_actions: int) -> None:
    net = _make_net(n_actions=n_actions)
    assert net(torch.zeros(1, 4, 84, 84)).shape == (1, n_actions)


@pytest.mark.unit
def test_no_standard_q_net_attribute() -> None:
    net = _make_net()
    assert not hasattr(net, "q_net"), "DuelingQNetwork must not retain the standard q_net MLP"


@pytest.mark.unit
def test_dueling_decomposition() -> None:
    net = _make_net(n_actions=6)
    net.eval()
    obs = torch.zeros(2, 4, 84, 84)
    with torch.no_grad():
        features = net.extract_features(obs, net.features_extractor)
        value = net.value_stream(features)
        advantage = net.advantage_stream(features)
        q = net(obs)
    expected = value + advantage - advantage.mean(dim=1, keepdim=True)
    assert torch.allclose(q, expected, atol=1e-5)


@pytest.mark.unit
def test_gradient_flows_through_both_streams() -> None:
    net = _make_net()
    net(torch.zeros(2, 4, 84, 84)).sum().backward()
    for name, p in net.named_parameters():
        if "value_stream" in name or "advantage_stream" in name:
            assert p.grad is not None, f"No gradient for {name}"
