"""DQN variant with a joint ghost-direction auxiliary prediction task.

Architecture
------------
                ┌─ Q-head ──────────────────────── Q-values (9 actions)
obs ─► encoder ─┤
                └─ GhostAuxHead ─ logits (4 ghosts × 5 dirs)

Both heads share the same ``TemporalCNNEncoder`` features. At each gradient
step the total loss is:

    loss = td_loss + alpha * mean_CE(ghost_logits, ghost_labels)

Ghost direction labels are collected in-flight by reading the ALE RAM wrapper
and stored in ``AuxReplayBuffer`` alongside the standard transition fields.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.policies import BaseModel
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.dqn.policies import CnnPolicy

from ai_rl.envs.ghost_labels import N_DIRS, N_GHOSTS, compute_ghost_directions


# ---------------------------------------------------------------------------
# Custom replay-buffer sample type
# ---------------------------------------------------------------------------

class AuxReplayBufferSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor
    rewards: torch.Tensor
    ghost_directions: torch.Tensor   # (B, N_GHOSTS) int64


# ---------------------------------------------------------------------------
# Replay buffer with ghost direction storage
# ---------------------------------------------------------------------------

class AuxReplayBuffer(ReplayBuffer):
    """ReplayBuffer extended with a (buffer_size, N_GHOSTS) int8 ghost-label array."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ghost_dirs = np.zeros((self.buffer_size, N_GHOSTS), dtype=np.int8)

    # Public setter called by AuxDQN._store_transition before the parent add().
    def set_pending_ghost_dirs(self, dirs: np.ndarray) -> None:
        """Cache ghost directions to be written at the next add() call."""
        self._pending_ghost_dirs: np.ndarray = dirs

    def add(self, *args: Any, **kwargs: Any) -> None:
        idx = self.pos
        super().add(*args, **kwargs)
        pending = getattr(self, "_pending_ghost_dirs", None)
        if pending is not None:
            self._ghost_dirs[idx] = pending

    def _get_samples(
        self,
        batch_inds: np.ndarray,
        env: Any = None,
    ) -> AuxReplayBufferSamples:  # type: ignore[override]
        base: ReplayBufferSamples = super()._get_samples(batch_inds, env=env)
        ghost_dirs = torch.as_tensor(
            self._ghost_dirs[batch_inds].astype(np.int64),
            device=base.observations.device,
        )
        return AuxReplayBufferSamples(
            observations=base.observations,
            actions=base.actions,
            next_observations=base.next_observations,
            dones=base.dones,
            rewards=base.rewards,
            ghost_directions=ghost_dirs,
        )


# ---------------------------------------------------------------------------
# Policy with ghost auxiliary head
# ---------------------------------------------------------------------------

class AuxCnnPolicy(CnnPolicy):
    """CnnPolicy with an extra linear head for ghost-direction prediction."""

    def _build(self, lr_schedule: Any) -> None:
        super()._build(lr_schedule)
        # In SB3 DQNPolicy, features_extractor lives on q_net, not the policy object.
        feat_dim: int = self.q_net.features_extractor.features_dim
        self.ghost_aux_head = nn.Linear(feat_dim, N_GHOSTS * N_DIRS).to(self.device)
        # Re-create the optimizer so ghost_aux_head params are included.
        self.optimizer = self.optimizer_class(
            list(self.q_net.parameters()) + list(self.ghost_aux_head.parameters()),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def predict_ghost_directions(self, features: torch.Tensor) -> torch.Tensor:
        """Return (B, N_GHOSTS, N_DIRS) logits from pre-extracted encoder features."""
        return self.ghost_aux_head(features).view(-1, N_GHOSTS, N_DIRS)


# ---------------------------------------------------------------------------
# DQN with joint auxiliary loss
# ---------------------------------------------------------------------------

class AuxDQN(DQN):
    """DQN that adds a ghost-direction auxiliary loss during training.

    Extra constructor args
    ---------------------
    ghost_aux_alpha : float
        Weight for the auxiliary CE loss (total = td_loss + alpha * aux_loss).
    """

    def __init__(self, *args: Any, ghost_aux_alpha: float = 0.1, **kwargs: Any) -> None:
        self._ghost_aux_alpha = ghost_aux_alpha
        self._last_ram: np.ndarray | None = None
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ #
    # Override _setup_model to swap in AuxReplayBuffer and AuxCnnPolicy   #
    # ------------------------------------------------------------------ #

    def _setup_model(self) -> None:
        # Patch policy_class before parent sets up the model
        self.policy_class = AuxCnnPolicy
        super()._setup_model()
        # Replace the replay buffer with our extended version
        self.replay_buffer = AuxReplayBuffer(
            self.buffer_size,
            self.observation_space,
            self.action_space,
            device=self.device,
            n_envs=self.n_envs,
            optimize_memory_usage=self.optimize_memory_usage,
            handle_timeout_termination=not self.optimize_memory_usage,
        )

    # ------------------------------------------------------------------ #
    # Intercept transition storage to attach ghost direction labels        #
    # ------------------------------------------------------------------ #

    def _store_transition(
        self,
        replay_buffer: ReplayBuffer,
        buffer_action: np.ndarray,
        new_obs: np.ndarray,
        reward: np.ndarray,
        dones: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        curr_ram: np.ndarray | None = infos[0].get("ale_ram") if infos else None

        if curr_ram is not None and self._last_ram is not None:
            ghost_dirs = compute_ghost_directions(self._last_ram, curr_ram)
        else:
            ghost_dirs = np.zeros(N_GHOSTS, dtype=np.int8)

        if isinstance(replay_buffer, AuxReplayBuffer):
            replay_buffer.set_pending_ghost_dirs(ghost_dirs)

        self._last_ram = curr_ram
        super()._store_transition(replay_buffer, buffer_action, new_obs, reward, dones, infos)

    # ------------------------------------------------------------------ #
    # Override train() to add auxiliary loss                              #
    # ------------------------------------------------------------------ #

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # SB3 collects rollouts in eval mode; switch back to train mode for gradient steps.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        td_losses: list[float] = []
        aux_losses: list[float] = []

        for _ in range(gradient_steps):
            replay_data: AuxReplayBufferSamples = self.replay_buffer.sample(  # type: ignore[assignment]
                batch_size, env=self._vec_normalize_env
            )

            with torch.no_grad():
                next_q = self.q_net_target(replay_data.next_observations)
                next_q, _ = next_q.max(dim=1)
                target_q = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q.reshape(-1, 1)

            # Extract features ONCE so the GRU forward pass runs only once per step.
            # q_net.extract_features handles obs normalisation before calling the encoder.
            features = self.policy.q_net.extract_features(
                replay_data.observations, self.policy.q_net.features_extractor
            )

            # TD loss through the Q-head
            current_q = torch.gather(
                self.policy.q_net.q_net(features),
                dim=1,
                index=replay_data.actions.long(),
            )
            td_loss = F.huber_loss(current_q, target_q)

            # Auxiliary cross-entropy loss on ghost movement direction
            ghost_logits = self.policy.predict_ghost_directions(features)
            aux_loss = F.cross_entropy(
                ghost_logits.reshape(-1, N_DIRS),
                replay_data.ghost_directions.reshape(-1),
            )

            loss = td_loss + self._ghost_aux_alpha * aux_loss

            self.policy.optimizer.zero_grad()
            loss.backward()
            # Clip both q_net and ghost_aux_head gradients
            torch.nn.utils.clip_grad_norm_(
                list(self.policy.q_net.parameters()) + list(self.policy.ghost_aux_head.parameters()),
                self.max_grad_norm,
            )
            self.policy.optimizer.step()

            td_losses.append(td_loss.item())
            aux_losses.append(aux_loss.item())

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(td_losses)))
        self.logger.record("train/aux_ghost_loss", float(np.mean(aux_losses)))
