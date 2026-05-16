"""Dueling Q-Network architecture (Wang et al. 2016).

Replaces SB3's standard linear Q-head with separate Value and Advantage streams:
  Q(s,a) = V(s) + A(s,a) - mean_a(A(s,·))

DuelingCnnPolicy swaps in DuelingQNetwork via make_q_net(), keeping every other
SB3 DQN mechanism (target net, replay buffer, epsilon schedule) intact.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import PyTorchObs
from stable_baselines3.dqn.policies import CnnPolicy, QNetwork


class DuelingQNetwork(QNetwork):
    """QNetwork with dueling value/advantage streams."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        net_arch: list[int] | None = None,
        activation_fn: type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
    ) -> None:
        super().__init__(
            observation_space,
            action_space,
            features_extractor,
            features_dim,
            net_arch,
            activation_fn,
            normalize_images,
        )
        # Remove the standard MLP Q-head built by QNetwork.__init__.
        # del on an nn.Module attribute calls Module.__delattr__, which pops
        # the submodule from self._modules — state_dict() will not contain q_net.* keys.
        del self.q_net

        n_actions = int(action_space.n)
        hidden = 256
        self.value_stream = nn.Sequential(
            nn.Linear(features_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(features_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: PyTorchObs) -> torch.Tensor:
        """Return Q-values using dueling decomposition Q = V + A - mean(A)."""
        features = self.extract_features(obs, self.features_extractor)
        value = self.value_stream(features)           # (B, 1)
        advantage = self.advantage_stream(features)   # (B, n_actions)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class DuelingCnnPolicy(CnnPolicy):
    """DQNPolicy that creates a DuelingQNetwork instead of the standard QNetwork."""

    def make_q_net(self) -> DuelingQNetwork:
        """Return a DuelingQNetwork with a freshly constructed features extractor."""
        net_args: dict[str, Any] = self._update_features_extractor(
            self.net_args, features_extractor=None
        )
        return DuelingQNetwork(**net_args).to(self.device)
