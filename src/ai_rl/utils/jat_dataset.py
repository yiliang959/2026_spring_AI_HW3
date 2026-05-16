"""JAT dataset loader for Behavioral Cloning.

Loads episodes from the jat-project/jat-dataset (saved via download_bc_resources.py).
Each JAT episode already provides pre-processed 84×84 observations stacked into
n_stack channels (NHWC uint8), so no additional preprocessing is needed beyond
transposing to CHW and normalising to [0, 1].

Verified schema (2026-05-17):
  image_observations: (T, 84, 84, 4) uint8  — 4-frame stack per timestep, HWC order
  discrete_actions:   (T,)           int64
  rewards:            (T,)           float64
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# Maps game name → number of discrete actions in ALE/Gymnasium
GAME_N_ACTIONS: dict[str, int] = {
    "mspacman": 9,
    "qbert": 6,
    "venture": 18,
}


class JATBCDataset(Dataset):
    """PyTorch Dataset built from JAT dataset episodes for Behavioral Cloning.

    Each sample is one (observation, action) pair from an expert episode.
    Observations are already 4-frame stacked 84×84 grayscale images.

    Args:
        game: One of "mspacman", "qbert", "venture".
        data_dir: Root data directory (parent of jat/{game}/).
        split: HuggingFace dataset split ("train" or "test").
        max_episodes: Cap number of episodes (useful for quick debug runs).
    """

    def __init__(
        self,
        game: str,
        data_dir: str | Path,
        split: str = "train",
        max_episodes: int | None = None,
    ) -> None:
        if game not in GAME_N_ACTIONS:
            raise ValueError(f"Unknown game '{game}'. Choices: {list(GAME_N_ACTIONS)}")

        self.game = game
        self.n_actions = GAME_N_ACTIONS[game]

        dataset_path = Path(data_dir) / "jat" / game
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"JAT dataset not found at {dataset_path}. "
                "Run scripts/download_bc_resources.py first."
            )

        from datasets import load_from_disk  # type: ignore[import]

        ds = load_from_disk(str(dataset_path))
        episodes = ds[split] if split in ds else ds[list(ds.keys())[0]]

        n_eps = len(episodes)
        if max_episodes is not None:
            n_eps = min(n_eps, max_episodes)

        # Pre-collect all (obs, action) pairs from each episode
        # obs shape per timestep: (84, 84, 4) uint8 → transpose to (4, 84, 84)
        obs_list: list[np.ndarray] = []
        action_list: list[int] = []

        for i in range(n_eps):
            ep = episodes[i]
            obs_ep = np.array(ep["image_observations"])   # (T, 84, 84, 4)
            act_ep = np.array(ep["discrete_actions"])      # (T,)
            T = min(len(obs_ep), len(act_ep))
            for t in range(T):
                # HWC → CHW
                obs_list.append(obs_ep[t].transpose(2, 0, 1))  # (4, 84, 84)
                action_list.append(int(act_ep[t]))

        # Stack into contiguous arrays for fast __getitem__
        self._obs = np.stack(obs_list, axis=0)          # (N, 4, 84, 84) uint8
        self._actions = np.array(action_list, dtype=np.int64)  # (N,)

    def __len__(self) -> int:
        return len(self._actions)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.from_numpy(self._obs[idx]).float() / 255.0   # (4, 84, 84) in [0, 1]
        action = torch.tensor(self._actions[idx], dtype=torch.long)
        return obs, action

    @property
    def n_actions_count(self) -> int:
        """Number of discrete actions for this game."""
        return self.n_actions
