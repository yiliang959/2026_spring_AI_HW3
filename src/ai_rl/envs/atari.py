"""Generic Atari environment factory for any ALE game.

Applies the same preprocessing pipeline used by make_mspacman_env():
  gym.make → AtariPreprocessing → FrameStackObservation → RecordEpisodeStatistics
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ale_py
import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv


def make_atari_env(
    game_id: str,
    n_stack: int = 4,
    seed: int | None = None,
    render_mode: str | None = None,
) -> gym.Env:
    """Build a fully-preprocessed single Atari environment.

    Returns (n_stack, 84, 84) uint8 observations, consistent with MsPacmanCNN input.
    """
    gym.register_envs(ale_py)

    env: gym.Env = gym.make(
        game_id,
        frameskip=1,
        repeat_action_probability=0.0,
        render_mode=render_mode,
    )
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=False,
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=n_stack)
    env = gym.wrappers.RecordEpisodeStatistics(env)

    if seed is not None:
        env.reset(seed=seed)

    return env


def make_atari_vec_env(
    game_id: str,
    n_envs: int,
    n_stack: int = 4,
    seed: int | None = None,
) -> Any:
    """Build a SubprocVecEnv with n_envs parallel workers for the given game."""

    def _make_single(rank: int) -> Callable[[], gym.Env]:
        def _init() -> gym.Env:
            return make_atari_env(
                game_id=game_id,
                n_stack=n_stack,
                seed=None if seed is None else seed + rank,
            )

        return _init

    return SubprocVecEnv([_make_single(i) for i in range(n_envs)])
