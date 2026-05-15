from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from chiller_rl.envs.mspacman import RewardShapingConfig, RewardShapingWrapper


def _make_wrapper(death_penalty: float = 0.0, ghost_bonus: float = 0.0) -> RewardShapingWrapper:
    """Build a RewardShapingWrapper around a mocked inner env."""
    import gymnasium as gym

    inner: Any = MagicMock(spec=gym.Env)
    inner.observation_space = gym.spaces.Box(0, 255, (84, 84), np.uint8)
    inner.action_space = gym.spaces.Discrete(9)
    inner.reset.return_value = (np.zeros((84, 84), dtype=np.uint8), {"lives": 3})

    config = RewardShapingConfig(death_penalty=death_penalty, ghost_bonus=ghost_bonus)
    wrapper = RewardShapingWrapper(inner, config)
    wrapper.reset()
    return wrapper


def _set_step(wrapper: RewardShapingWrapper, reward: float, lives: int) -> None:
    """Configure the inner mock to return the given reward and lives on next step()."""
    wrapper.env.step.return_value = (
        np.zeros((84, 84), dtype=np.uint8),
        reward,
        False,
        False,
        {"lives": lives},
    )


@pytest.mark.unit
def test_death_penalty_applied_on_life_loss() -> None:
    """Wrapper subtracts death_penalty when lives decrease."""
    wrapper = _make_wrapper(death_penalty=-50.0)
    _set_step(wrapper, reward=10.0, lives=2)  # lives 3 → 2

    _, shaped, _, _, info = wrapper.step(0)

    assert shaped == pytest.approx(10.0 - 50.0)
    assert info["death"] is True
    assert info["ghost_kill"] is False


@pytest.mark.unit
def test_ghost_bonus_applied_on_high_reward() -> None:
    """Wrapper adds ghost_bonus when raw reward meets threshold."""
    wrapper = _make_wrapper(ghost_bonus=50.0)
    _set_step(wrapper, reward=200.0, lives=3)

    _, shaped, _, _, info = wrapper.step(0)

    assert shaped == pytest.approx(200.0 + 50.0)
    assert info["ghost_kill"] is True
    assert info["death"] is False


@pytest.mark.unit
def test_no_shaping_passthrough() -> None:
    """Zero penalty and bonus leave the reward unchanged."""
    wrapper = _make_wrapper()
    _set_step(wrapper, reward=40.0, lives=3)

    _, shaped, _, _, info = wrapper.step(0)

    assert shaped == pytest.approx(40.0)
    assert info["ghost_kill"] is False
    assert info["death"] is False


@pytest.mark.unit
def test_simultaneous_ghost_kill_and_death() -> None:
    """Both bonuses fire when a ghost kill and life loss happen in the same step."""
    wrapper = _make_wrapper(death_penalty=-50.0, ghost_bonus=50.0)
    _set_step(wrapper, reward=200.0, lives=2)  # lives 3 → 2

    _, shaped, _, _, info = wrapper.step(0)

    assert shaped == pytest.approx(200.0 - 50.0 + 50.0)
    assert info["ghost_kill"] is True
    assert info["death"] is True


@pytest.mark.unit
def test_info_flags_always_present() -> None:
    """ghost_kill and death keys are always added to info."""
    wrapper = _make_wrapper()
    _set_step(wrapper, reward=10.0, lives=3)

    _, _, _, _, info = wrapper.step(0)

    assert "ghost_kill" in info
    assert "death" in info


@pytest.mark.unit
def test_dot_reward_does_not_trigger_ghost_kill() -> None:
    """Reward of 80 (max pure-dot value) does not count as a ghost kill."""
    wrapper = _make_wrapper(ghost_bonus=50.0)
    _set_step(wrapper, reward=80.0, lives=3)

    _, shaped, _, _, info = wrapper.step(0)

    assert shaped == pytest.approx(80.0)
    assert info["ghost_kill"] is False


@pytest.mark.unit
def test_ale_lives_key_fallback() -> None:
    """Wrapper handles the older 'ale.lives' info key from legacy ale_py."""
    import gymnasium as gym

    inner: Any = MagicMock(spec=gym.Env)
    inner.observation_space = gym.spaces.Box(0, 255, (84, 84), np.uint8)
    inner.action_space = gym.spaces.Discrete(9)
    inner.reset.return_value = (np.zeros((84, 84), dtype=np.uint8), {"ale.lives": 3})
    inner.step.return_value = (
        np.zeros((84, 84), dtype=np.uint8),
        10.0,
        False,
        False,
        {"ale.lives": 2},
    )

    config = RewardShapingConfig(death_penalty=-50.0)
    wrapper = RewardShapingWrapper(inner, config)
    wrapper.reset()
    _, shaped, _, _, info = wrapper.step(0)

    assert shaped == pytest.approx(10.0 - 50.0)
    assert info["death"] is True
