from __future__ import annotations

from collections.abc import Callable
from typing import Any, SupportsFloat

import ale_py
import gymnasium as gym
from pydantic import BaseModel

gymnasium = gym  # alias so type checkers see the module reference used below


class RewardShapingConfig(BaseModel):
    """Shaping bonuses applied on top of the raw game reward."""

    death_penalty: float = 0.0
    ghost_bonus: float = 0.0
    # Raw reward >= this threshold indicates a ghost kill.
    # Max pure-dot reward per 4-frame skip (pellet+3 dots) = 80 < threshold.
    # Min ghost reward = 200 > threshold. Prevents confusion between the two events.
    ghost_reward_threshold: float = 150.0


class RewardShapingWrapper(gym.Wrapper):  # type: ignore[type-arg]
    """Applies death penalty and ghost-eating bonus on top of raw ALE rewards."""

    def __init__(self, env: gym.Env, config: RewardShapingConfig) -> None:  # type: ignore[type-arg]
        super().__init__(env)
        self._config = config
        self._prev_lives: int = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset env and initialise life counter."""
        obs, info = self.env.reset(seed=seed, options=options)
        self._prev_lives = self._get_lives(info)
        return obs, info

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Apply shaping to reward; append ghost_kill and death flags to info."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        current_lives = self._get_lives(info)

        death_occurred = current_lives < self._prev_lives
        ghost_kill = float(reward) >= self._config.ghost_reward_threshold

        shaped: float = float(reward)
        if death_occurred:
            shaped += self._config.death_penalty
        if ghost_kill:
            shaped += self._config.ghost_bonus

        info["ghost_kill"] = ghost_kill
        info["death"] = death_occurred
        self._prev_lives = current_lives
        return obs, shaped, terminated, truncated, info

    @staticmethod
    def _get_lives(info: dict[str, Any]) -> int:
        """Return lives count from info dict; handles both ale_py key formats."""
        # ale_py >= 0.9 uses "lives"; older versions used "ale.lives"
        if "lives" in info:
            return int(info["lives"])
        if "ale.lives" in info:
            return int(info["ale.lives"])
        return 0


def make_mspacman_env(
    n_stack: int = 4,
    shaping: RewardShapingConfig | None = None,
    seed: int | None = None,
    render_mode: str | None = None,
    video_folder: str | None = None,
    episode_trigger: Callable[[int], bool] | None = None,
) -> gym.Env:  # type: ignore[type-arg]
    """Build a fully-preprocessed MsPacman env ready for SB3 DQN/PPO."""
    gym.register_envs(ale_py)

    env: gym.Env = gym.make(  # type: ignore[type-arg]
        "ALE/MsPacman-v5",
        frameskip=1,  # AtariPreprocessing handles frame skipping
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
    if video_folder is not None:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_folder,
            episode_trigger=episode_trigger or (lambda e: e % 100 == 0),
        )
    if shaping is not None:
        env = RewardShapingWrapper(env, shaping)
    env = gym.wrappers.FrameStackObservation(env, stack_size=n_stack)
    env = gym.wrappers.RecordEpisodeStatistics(env)

    if seed is not None:
        env.reset(seed=seed)

    return env


def make_mspacman_vec_env(
    n_envs: int,
    n_stack: int = 4,
    shaping: RewardShapingConfig | None = None,
    seed: int | None = None,
) -> Any:
    """Build SubprocVecEnv with n_envs parallel workers for PPO."""
    from stable_baselines3.common.vec_env import SubprocVecEnv

    def _make_single(rank: int) -> Callable[[], gym.Env]:  # type: ignore[type-arg]
        def _init() -> gym.Env:  # type: ignore[type-arg]
            return make_mspacman_env(
                n_stack=n_stack,
                shaping=shaping,
                seed=None if seed is None else seed + rank,
            )

        return _init

    return SubprocVecEnv([_make_single(i) for i in range(n_envs)])


def build_shaping(death_penalty: float, ghost_bonus: float) -> RewardShapingConfig | None:
    """Return a RewardShapingConfig when any shaping is active, else None."""
    if death_penalty == 0.0 and ghost_bonus == 0.0:
        return None
    return RewardShapingConfig(death_penalty=death_penalty, ghost_bonus=ghost_bonus)
