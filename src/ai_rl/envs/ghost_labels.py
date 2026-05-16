"""Ghost position extraction from ALE RAM and direction label utilities.

RAM addresses were identified empirically by running MsPacman-v5 and correlating
byte changes with screen-coordinate movements. Bytes 6-9 and 12-15 cover the four
ghosts; bytes 10 and 16 cover Pac-Man (used to sanity-check, not as labels).
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import numpy as np
import gymnasium as gym


# --- RAM address constants ---------------------------------------------------

N_GHOSTS: int = 4
N_DIRS: int = 5   # stationary + 4 cardinal

# (X_byte, Y_byte) per ghost — empirically identified from MsPacman-v5 ALE RAM
GHOST_X_BYTES: tuple[int, ...] = (6, 8, 12, 14)
GHOST_Y_BYTES: tuple[int, ...] = (7, 9, 13, 15)

# Direction label constants
DIR_STATIONARY = 0
DIR_NORTH      = 1   # Y decreasing on screen (top-origin)
DIR_SOUTH      = 2   # Y increasing
DIR_EAST       = 3   # X increasing
DIR_WEST       = 4   # X decreasing

# Minimum pixel-distance change to classify as moving (filters jitter)
_MOVE_THRESHOLD: int = 2


# --- Label computation -------------------------------------------------------

def compute_ghost_directions(ram_prev: np.ndarray, ram_curr: np.ndarray) -> np.ndarray:
    """Return int64 direction label (0-4) for each of the four ghosts.

    Resolves ambiguous diagonal moves by preferring the dominant axis.
    """
    labels = np.zeros(N_GHOSTS, dtype=np.int64)
    for i in range(N_GHOSTS):
        dx = int(ram_curr[GHOST_X_BYTES[i]]) - int(ram_prev[GHOST_X_BYTES[i]])
        dy = int(ram_curr[GHOST_Y_BYTES[i]]) - int(ram_prev[GHOST_Y_BYTES[i]])
        if abs(dx) < _MOVE_THRESHOLD and abs(dy) < _MOVE_THRESHOLD:
            labels[i] = DIR_STATIONARY
        elif abs(dx) >= abs(dy):
            labels[i] = DIR_EAST if dx > 0 else DIR_WEST
        else:
            labels[i] = DIR_SOUTH if dy > 0 else DIR_NORTH
    return labels


# --- Gymnasium wrapper -------------------------------------------------------

class ALERAMWrapper(gym.Wrapper):  # type: ignore[type-arg]
    """Appends ALE RAM snapshot to the info dict at every step and reset.

    AuxDQN reads ``info["ale_ram"]`` during transition storage to compute
    ghost direction labels without requiring a second env call.
    """

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset env and inject initial RAM into info."""
        obs, info = self.env.reset(seed=seed, options=options)
        info["ale_ram"] = self.env.unwrapped.ale.getRAM().copy()
        return obs, info

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Step env and inject current RAM into info."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["ale_ram"] = self.env.unwrapped.ale.getRAM().copy()
        return obs, reward, terminated, truncated, info
