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


def _available_ram_gb() -> float:
    """Return available system RAM in GB from /proc/meminfo."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    return 4.0  # conservative fallback


def compute_safe_max_episodes(
    n_total: int,
    bytes_per_episode: int,
    safety_gb: float = 2.5,
    overhead_gb: float = 1.5,
) -> int:
    """Return max episodes that fit safely in RAM."""
    usable = (_available_ram_gb() - safety_gb - overhead_gb) * (1024 ** 3)
    return max(1, min(n_total, int(usable / bytes_per_episode)))


class JATBCDataset(Dataset):
    """PyTorch Dataset built from JAT dataset episodes for Behavioral Cloning.

    Each sample is one (observation, action) pair from an expert episode.
    Observations are already 4-frame stacked 84×84 grayscale images.

    When ``max_episodes`` is None, automatically computes a safe episode cap
    based on available RAM so the process does not OOM. The episode cache is
    set to hold all loaded episodes, so after the first epoch all data is
    served from numpy arrays in RAM (fast subsequent epochs).

    Args:
        game: One of "mspacman", "qbert", "venture".
        data_dir: Root data directory (parent of jat/{game}/).
        split: HuggingFace dataset split ("train" or "test").
        max_episodes: Cap number of episodes. None = auto from available RAM.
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
        self._episodes = ds[split] if split in ds else ds[list(ds.keys())[0]]

        n_total = len(self._episodes)

        if max_episodes is None:
            # Probe one episode to get its byte size, then fit as many as RAM allows.
            probe = np.array(self._episodes[0]["image_observations"], dtype=np.uint8)
            ep_bytes = probe.nbytes
            n_eps = compute_safe_max_episodes(n_total, ep_bytes)
            print(f"[BC] {game}: auto max_episodes={n_eps}/{n_total} "
                  f"({ep_bytes/1e6:.0f} MB/ep, "
                  f"{n_eps*ep_bytes/1e9:.1f} GB total)")
        else:
            n_eps = min(n_total, max_episodes)

        # ep_cache holds ALL episodes we will ever use — no eviction.
        # After the first epoch, every __getitem__ is served from RAM.
        self._ep_cache_size = n_eps
        self._ep_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        # Build flat index using only the actions column (tiny int64 data)
        # so we never load the image column just to get episode lengths.
        all_actions = self._episodes["discrete_actions"]  # list[list[int]]
        self._index: list[tuple[int, int]] = []
        for ep_i, acts in enumerate(all_actions[:n_eps]):
            self._index.extend((ep_i, t) for t in range(len(acts)))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ep_i, t = self._index[idx]
        if ep_i not in self._ep_cache:
            ep = self._episodes[ep_i]
            self._ep_cache[ep_i] = (
                np.array(ep["image_observations"], dtype=np.uint8),  # (T,84,84,4)
                np.array(ep["discrete_actions"], dtype=np.int64),    # (T,)
            )
        obs_arr, act_arr = self._ep_cache[ep_i]
        # HWC (84,84,4) → CHW (4,84,84), normalise to [0,1]
        obs = torch.from_numpy(obs_arr[t].transpose(2, 0, 1)).float() / 255.0
        action = torch.tensor(int(act_arr[t]), dtype=torch.long)
        return obs, action

    def action_distribution(self) -> dict[int, int]:
        """Return {action_id: count} over all indexed samples.

        Useful for diagnosing data quality — a near-uniform distribution
        over a large action space suggests the dataset contains noisy or
        random-policy trajectories, which limits BC accuracy.
        """
        counts: dict[int, int] = {a: 0 for a in range(self.n_actions)}
        for ep_i, t in self._index:
            if ep_i not in self._ep_cache:
                ep = self._episodes[ep_i]
                self._ep_cache[ep_i] = (
                    np.array(ep["image_observations"], dtype=np.uint8),
                    np.array(ep["discrete_actions"], dtype=np.int64),
                )
            action = int(self._ep_cache[ep_i][1][t])
            counts[action] = counts.get(action, 0) + 1
        return counts

    @property
    def n_actions_count(self) -> int:
        """Number of discrete actions for this game."""
        return self.n_actions
