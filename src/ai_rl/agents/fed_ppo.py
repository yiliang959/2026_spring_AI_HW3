"""Federated PPO agent with optional FedProx regularisation.

FedPPO extends SB3's PPO with:
  1. get/set encoder weights for FedAvg aggregation
  2. set_global_encoder_weights() for FedProx proximal constraint
  3. Optional encoder warm-start from a pretrained or BC weight file

FedProx (Li et al. 2020) adds a proximal term to prevent local encoder drift:
    total_loss = ppo_loss + (mu/2) * ||encoder - encoder_global||^2

When mu=0 (default), FedPPO reduces to plain FedAvg with PPO.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance


class FedPPO(PPO):
    """PPO with federated encoder weight sharing and optional FedProx.

    Extra constructor parameters
    ----------------------------
    encoder_weight_path : str | Path | None
        Optional .pt file to warm-start the features_extractor after model setup.
    proximal_mu : float
        FedProx coefficient μ. 0 = plain FedAvg (no proximal constraint).
    """

    def __init__(
        self,
        *args: Any,
        encoder_weight_path: str | Path | None = None,
        proximal_mu: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self._encoder_weight_path = Path(encoder_weight_path) if encoder_weight_path else None
        self._proximal_mu = proximal_mu
        # Stored as a flat list of tensors on device for fast proximal computation.
        self._global_encoder_ref: list[torch.Tensor] | None = None
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        if self._encoder_weight_path is not None:
            self._load_encoder(self._encoder_weight_path)

    def _load_encoder(self, weight_path: Path) -> None:
        """Load CNN encoder weights into the policy features_extractor."""
        weights: dict[str, torch.Tensor] = torch.load(
            weight_path, map_location="cpu", weights_only=True
        )
        missing, unexpected = self.policy.features_extractor.load_state_dict(
            weights, strict=False
        )
        if unexpected:
            raise ValueError(
                f"Unexpected keys loading encoder from {weight_path}: {unexpected}"
            )
        print(f"[FedPPO] Loaded encoder from {weight_path} ({len(weights)} tensors)")

    # ── FL interface ─────────────────────────────────────────────────────── #

    def get_encoder_weights(self) -> dict[str, torch.Tensor]:
        """Return a CPU copy of the policy features_extractor state dict."""
        return {
            k: v.cpu().clone()
            for k, v in self.policy.features_extractor.state_dict().items()
        }

    def set_encoder_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load aggregated encoder weights into the policy features_extractor."""
        self.policy.features_extractor.load_state_dict(weights)

    def set_global_encoder_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Cache global encoder as a frozen tensor list for FedProx computation."""
        self._global_encoder_ref = [
            v.to(self.device).detach() for v in weights.values()
        ]

    # ── Training with proximal term ───────────────────────────────────────── #

    def train(self) -> None:
        """PPO update with optional FedProx proximal regularisation."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses: list[float] = []
        pg_losses: list[float] = []
        value_losses: list[float] = []
        clip_fractions: list[float] = []
        proximal_losses: list[float] = []

        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl_divs: list[float] = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(policy_loss.item())
                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -torch.mean(-log_prob)
                else:
                    entropy_loss = -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # FedProx proximal term — only when global reference is available.
                if self._global_encoder_ref is not None and self._proximal_mu > 0.0:
                    prox = sum(
                        ((p - g) ** 2).sum()
                        for p, g in zip(
                            self.policy.features_extractor.parameters(),
                            self._global_encoder_ref,
                        )
                    )
                    prox_loss = (self._proximal_mu / 2.0) * prox
                    loss = loss + prox_loss
                    proximal_losses.append(prox_loss.item())

                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = torch.mean((torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(float(approx_kl_div))

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(),
            self.rollout_buffer.returns.flatten(),
        )

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if proximal_losses:
            self.logger.record("train/proximal_loss", np.mean(proximal_losses))
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", torch.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
