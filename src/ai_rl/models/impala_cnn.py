"""IMPALA-style CNN encoder for Atari pixel observations.

Espeholt et al. (2018) "IMPALA: Scalable Distributed Deep-RL with Importance
Weighted Actor-Learner Architectures", arXiv:1802.01561.

Architecture per stack:
    Conv(C_in → C_out, 3×3, pad=1) → MaxPool(3, stride=2)
    → ResBlock(C_out) → ResBlock(C_out)
ResBlock:
    ReLU → Conv(C, 3×3, pad=1) → ReLU → Conv(C, 3×3, pad=1) + skip

Three stacks with channels [16, 32, 32] process (n_stack, 84, 84) down to
~(32, 10, 10), which is flattened and projected to features_dim.
"""

from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class _ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self._conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self._conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return residual output; skip connection preserves spatial dimensions."""
        out = torch.relu(x)
        out = torch.relu(self._conv1(out))
        out = self._conv2(out)
        return out + x


class _ConvStack(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self._net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            _ResBlock(out_channels),
            _ResBlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._net(x)


class ImpalaCNN(BaseFeaturesExtractor):
    """IMPALA CNN feature extractor (small variant: channels [16, 32, 32]).

    Produces richer spatial features than the Mnih 2015 CNN at ~3× the
    parameter count, improving representation quality for FL encoder sharing.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 256,
    ) -> None:
        super().__init__(observation_space, features_dim)
        n_input_channels: int = observation_space.shape[0]
        self._cnn = nn.Sequential(
            _ConvStack(n_input_channels, 16),
            _ConvStack(16, 32),
            _ConvStack(32, 32),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flatten: int = self._cnn(sample).shape[1]
        self._linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return feature vector from stacked grayscale frames."""
        return self._linear(self._cnn(observations))
