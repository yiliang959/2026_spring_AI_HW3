from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class Algorithm(str, Enum):
    """Supported RL algorithms."""

    DQN = "dqn"
    PPO = "ppo"


class Encoder(str, Enum):
    """Feature extractor architecture."""

    MNIH2015 = "mnih2015"       # original channel-stacked CNN (Mnih et al. 2015)
    TEMPORAL_GRU = "temporal_gru"  # per-frame CNN + GRU temporal encoder


class DQNConfig(BaseModel):
    """DQN hyperparameters."""

    buffer_size: int = 100_000
    learning_rate: float = 1e-4
    batch_size: int = 32
    gamma: float = 0.99
    target_update_interval: int = 1_000
    # epsilon decays from 1.0 to 0.1 over the first 10% of total_timesteps (= 100k of 1M)
    exploration_fraction: float = 0.1
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.1
    learning_starts: int = 50_000
    train_freq: int = 4
    optimize_memory_usage: bool = False


class PPOConfig(BaseModel):
    """PPO hyperparameters (standard Atari defaults)."""

    learning_rate: float = 2.5e-4
    n_steps: int = 128
    batch_size: int = 256
    n_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.1
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


class GhostAuxConfig(BaseModel):
    """Config for the joint ghost-direction auxiliary task."""

    enabled: bool = True
    alpha: float = 0.1   # auxiliary loss weight: total = td_loss + alpha * aux_loss


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    experiment_name: str
    algorithm: Algorithm = Algorithm.DQN
    encoder: Encoder = Encoder.TEMPORAL_GRU
    n_stack: int = 4
    death_penalty: float = 0.0
    ghost_bonus: float = 0.0
    # DQN must be 1; PPO supports 4–8 parallel envs
    num_envs: int = 1
    total_timesteps: int = 10_000_000
    eval_freq: int = 100_000
    eval_episodes: int = 10
    checkpoint_freq: int = 500_000
    seeds: list[int] = Field(default_factory=lambda: [42, 123, 777])
    log_dir: str = "runs/mspacman"
    checkpoint_dir: str = "checkpoints/mspacman"
    video_dir: str = "videos/mspacman"
    features_dim: int = 512
    gru_hidden: int = 512
    ghost_aux: GhostAuxConfig = Field(default_factory=GhostAuxConfig)
    dqn: DQNConfig = Field(default_factory=DQNConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)


def load_pretrained_encoder(
    model: Any,
    weight_path: str | Path,
    encoder_attr: str = "policy.features_extractor",
) -> None:
    """Load saved CNN encoder weights into a model's feature extractor in-place.

    Args:
        model: SB3 or custom model that has a nested features_extractor attribute.
        weight_path: Path to a .pt file produced by BCTrainer.save_encoder_weights()
            or pretrained.save_cnn_weights().
        encoder_attr: Dot-separated attribute path to the features extractor
            (default matches SB3 DQN policy layout).
    """
    import torch

    weights: dict[str, torch.Tensor] = torch.load(Path(weight_path), map_location="cpu", weights_only=True)

    # Navigate nested attribute (e.g. "policy.features_extractor")
    obj = model
    for part in encoder_attr.split("."):
        obj = getattr(obj, part)

    missing, unexpected = obj.load_state_dict(weights, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys when loading encoder weights: {unexpected}")
    if missing:
        print(f"[weight_init] Missing keys (will remain randomly initialised): {missing}")
    else:
        print(f"[weight_init] Loaded {len(weights)} tensors from {weight_path}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return base with override applied; nested dicts are merged recursively."""
    merged = base.copy()
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_experiment_config(base_yaml: Path, variant: dict[str, Any]) -> ExperimentConfig:
    """Load base YAML and deep-merge a variant dict, then validate."""
    base: dict[str, Any] = yaml.safe_load(base_yaml.read_text()) or {}
    merged = _deep_merge(base, variant)
    return ExperimentConfig.model_validate(merged)
