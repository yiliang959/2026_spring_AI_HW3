"""Federated Dueling DQN agent for multi-game representation sharing.

FedDuelingDQN extends SB3's DQN with:
  1. Dueling Q-Network head (via DuelingCnnPolicy)
  2. Optional encoder warm-start from a pretrained or BC weight file
  3. get/set encoder weights for FedAvg aggregation
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import DQN

from ai_rl.models.dueling_head import DuelingCnnPolicy


class FedDuelingDQN(DQN):
    """DQN with Dueling Q-Network and federated encoder weight sharing.

    Extra constructor parameters
    ----------------------------
    encoder_weight_path : str | Path | None
        Optional .pt file (keys: _cnn.*, _linear.*) to warm-start the CNN encoder
        in both q_net and q_net_target after the model is built.
    """

    def __init__(
        self,
        *args: Any,
        encoder_weight_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        self._encoder_weight_path = Path(encoder_weight_path) if encoder_weight_path else None
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        # Must be set before super()._setup_model() calls self.policy_class(...).
        # Mirrors the AuxDQN pattern in agents/aux_dqn.py exactly.
        self.policy_class = DuelingCnnPolicy
        super()._setup_model()
        if self._encoder_weight_path is not None:
            self._load_encoder(self._encoder_weight_path)

    def _load_encoder(self, weight_path: Path) -> None:
        """Load CNN encoder weights into both q_net and q_net_target."""
        weights: dict[str, torch.Tensor] = torch.load(
            weight_path, map_location="cpu", weights_only=True
        )
        missing, unexpected = self.policy.q_net.features_extractor.load_state_dict(
            weights, strict=False
        )
        if unexpected:
            raise ValueError(
                f"Unexpected keys loading encoder from {weight_path}: {unexpected}"
            )
        self.policy.q_net_target.features_extractor.load_state_dict(weights, strict=False)
        print(f"[FedDuelingDQN] Loaded encoder from {weight_path} ({len(weights)} tensors)")

    def get_encoder_weights(self) -> dict[str, torch.Tensor]:
        """Return a CPU copy of the online q_net features_extractor state dict."""
        return {
            k: v.cpu().clone()
            for k, v in self.policy.q_net.features_extractor.state_dict().items()
        }

    def set_encoder_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load aggregated encoder weights into both q_net and q_net_target."""
        self.policy.q_net.features_extractor.load_state_dict(weights)
        self.policy.q_net_target.features_extractor.load_state_dict(weights)
