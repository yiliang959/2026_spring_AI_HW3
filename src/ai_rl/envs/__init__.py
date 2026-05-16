"""Gymnasium-compatible environments."""

from ai_rl.envs.atari import make_atari_env, make_atari_vec_env
from ai_rl.envs.mspacman import (
    RewardShapingConfig,
    RewardShapingWrapper,
    build_shaping,
    make_mspacman_env,
    make_mspacman_vec_env,
)

__all__ = [
    "RewardShapingConfig",
    "RewardShapingWrapper",
    "build_shaping",
    "make_mspacman_env",
    "make_mspacman_vec_env",
    "make_atari_env",
    "make_atari_vec_env",
]
