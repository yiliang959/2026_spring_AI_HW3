from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MsPacmanCNN(BaseFeaturesExtractor):
    """Mnih et al. 2015 CNN feature extractor for MsPacman pixel observations."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 512,
    ) -> None:
        super().__init__(observation_space, features_dim)
        n_input_channels: int = observation_space.shape[0]  # = n_stack
        self._cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        # compute flattened size from a dummy forward pass (avoids hardcoding for variable n_stack)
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
