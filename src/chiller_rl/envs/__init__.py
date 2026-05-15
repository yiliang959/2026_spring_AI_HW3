"""Gymnasium-compatible environments."""

from chiller_rl.envs.mspacman import (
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
]
