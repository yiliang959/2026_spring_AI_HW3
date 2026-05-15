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


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    experiment_name: str
    algorithm: Algorithm = Algorithm.DQN
    n_stack: int = 4
    death_penalty: float = 0.0
    ghost_bonus: float = 0.0
    # DQN must be 1; PPO supports 4–8 parallel envs
    num_envs: int = 1
    total_timesteps: int = 1_000_000
    eval_freq: int = 50_000
    eval_episodes: int = 10
    checkpoint_freq: int = 100_000
    seeds: list[int] = Field(default_factory=lambda: [42, 123, 777])
    log_dir: str = "runs/mspacman"
    checkpoint_dir: str = "checkpoints/mspacman"
    video_dir: str = "videos/mspacman"
    features_dim: int = 512
    dqn: DQNConfig = Field(default_factory=DQNConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)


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
