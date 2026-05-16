from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class TemporalCNNEncoder(BaseFeaturesExtractor):
    """Per-frame CNN + GRU encoder that treats the frame stack as an ordered sequence.

    Unlike the Mnih 2015 CNN which flattens frames into channels (losing temporal order),
    this encoder runs a shared CNN on each frame independently, then feeds the resulting
    feature sequence through a GRU so the model can reason about motion direction and speed.

    Architecture:
        (B, n_stack, 84, 84) → shared CNN per frame → (B, n_stack, 256)
                              → GRU(256 → gru_hidden) → final hidden state
                              → Linear → (B, features_dim)
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 512,
        gru_hidden: int = 512,
    ) -> None:
        super().__init__(observation_space, features_dim)
        self._n_stack: int = observation_space.shape[0]

        # Shared CNN — processes one grayscale frame at a time.
        # Conv3 uses 128 filters (vs 64 in Mnih 2015) for richer high-level features.
        self._frame_cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, *observation_space.shape[1:])
            cnn_out_dim: int = self._frame_cnn(dummy).shape[1]

        # Project each frame's CNN output to a smaller dim before the GRU to keep
        # the recurrent weight matrix manageable (6272 → 256).
        _frame_dim = 256
        self._frame_proj = nn.Sequential(
            nn.Linear(cnn_out_dim, _frame_dim),
            nn.ReLU(),
        )

        self._gru = nn.GRU(input_size=_frame_dim, hidden_size=gru_hidden, batch_first=True)

        self._head = nn.Sequential(
            nn.Linear(gru_hidden, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return temporal feature vector from an ordered stack of preprocessed frames."""
        b = observations.shape[0]

        # Reshape to process each frame independently through the shared CNN.
        # observations: (B, n_stack, H, W) — already float32 [0, 1] after SB3 preprocessing
        frames = observations.reshape(b * self._n_stack, 1, observations.shape[2], observations.shape[3])
        frame_feats = self._frame_cnn(frames)                        # (B*n_stack, cnn_out)
        frame_feats = self._frame_proj[0](frame_feats)               # Linear
        frame_feats = self._frame_proj[1](frame_feats)               # ReLU
        frame_feats = frame_feats.reshape(b, self._n_stack, -1)      # (B, n_stack, 256)

        # GRU treats frames as a causal sequence: frame[t-3] → frame[t-2] → ... → frame[t]
        _, h_n = self._gru(frame_feats)   # h_n: (1, B, gru_hidden)
        return self._head(h_n.squeeze(0)) # (B, features_dim)
