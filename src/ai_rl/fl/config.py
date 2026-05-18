"""Pydantic config models for federated multi-game RL experiments."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from ai_rl.utils.training import Algorithm, DQNConfig, PPOConfig, _deep_merge


class EncoderInit(str, Enum):
    """CNN encoder weight initialisation strategy for a FL client."""

    RANDOM = "random"
    PRETRAINED = "pretrained"
    BC = "bc"


class GameClientConfig(BaseModel):
    """Per-game FL client configuration."""

    game_id: str
    n_actions: int
    encoder_init: EncoderInit = EncoderInit.RANDOM
    encoder_weight_path: str | None = None


class FLConfig(BaseModel):
    """Top-level federated learning experiment configuration."""

    experiment_name: str
    algorithm: Algorithm = Algorithm.DQN
    n_stack: int = 4
    num_envs: int = 1
    agg_freq: int = 10_000
    total_timesteps: int = 1_000_000
    eval_freq: int = 50_000
    eval_episodes: int = 5
    checkpoint_freq: int = 200_000
    seeds: list[int] = Field(default_factory=lambda: [42, 123, 777])
    log_dir: str = "runs/multigame"
    checkpoint_dir: str = "checkpoints/multigame"
    features_dim: int = 512
    mu: float = 0.0
    clients: list[GameClientConfig] = Field(default_factory=list)
    dqn: DQNConfig = Field(default_factory=DQNConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)


def load_fl_config(base_yaml: Path, variant: dict[str, Any]) -> FLConfig:
    """Load base YAML and deep-merge a variant dict, then validate as FLConfig."""
    base: dict[str, Any] = yaml.safe_load(base_yaml.read_text()) or {}
    merged = _deep_merge(base, variant)
    return FLConfig.model_validate(merged)
