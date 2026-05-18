"""Quick greedy eval of all Stage-1 and Stage-2 final checkpoints.

Runs 5 episodes per checkpoint (no rendering), then prints a SOTA comparison table.
Usage:
    python scripts/quick_eval_all.py [--n-episodes N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

# Register custom policy/encoder classes so SB3 can deserialise checkpoints.
import ai_rl.agents.aux_dqn  # noqa: F401  registers AuxCnnPolicy
import ai_rl.models.temporal_cnn  # noqa: F401  registers TemporalCNNEncoder
import ai_rl.models.dueling_head  # noqa: F401  registers DuelingCnnPolicy
import ai_rl.models.atari_cnn  # noqa: F401  registers MsPacmanCNN

from ai_rl.agents.aux_dqn import AuxDQN
from ai_rl.agents.fed_dqn import FedDuelingDQN
from ai_rl.envs.atari import make_atari_env
from ai_rl.envs.mspacman import make_mspacman_env

ROOT = Path(__file__).resolve().parents[1]

# ── SOTA baselines ─────────────────────────────────────────────────────────────
SOTA: dict[str, dict] = {
    "mspacman": {
        "random": 307, "human_baseline": 6_952, "dqn_2015": 2_311,
        "rainbow": 6_283, "agent57": 7_342, "bbf_2023": 11_573,
    },
    "qbert": {
        "random": 164, "human_baseline": 13_455, "dqn_2015": 10_596,
        "rainbow": 33_818, "agent57": 28_657, "gdi_2021": 351_200,
    },
    "venture": {
        "random": 0, "human_baseline": 1_188, "dqn_2015": 380,
        "rainbow": 5_732, "agent57": 1_602,
    },
}

# ── Stage-1 checkpoints (AuxDQN, MsPacman only) ────────────────────────────────
STAGE1: list[tuple[str, str]] = [
    ("S1-A baseline",    "checkpoints/mspacman/exp1_A_baseline_seed42/best_model.zip"),
    ("S1-B death_pen",   "checkpoints/mspacman/exp1_B_death_penalty_seed42/best_model.zip"),
    ("S1-C ghost_bonus", "checkpoints/mspacman/exp1_C_ghost_bonus_seed42/best_model.zip"),
    ("S1-D combined",    "checkpoints/mspacman/exp1_D_combined_seed42/best_model.zip"),
]

# ── Stage-2 checkpoints (FedDuelingDQN, 3 games) ──────────────────────────────
GAMES = {
    "mspacman": "ALE/MsPacman-v5",
    "qbert":    "ALE/Qbert-v5",
    "venture":  "ALE/Venture-v5",
}
GAME_ZIP = {
    "mspacman": "ALE_MsPacman_v5_final.zip",
    "qbert":    "ALE_Qbert_v5_final.zip",
    "venture":  "ALE_Venture_v5_final.zip",
}

STAGE2_DIRS: list[tuple[str, str]] = [
    ("S2-A random_init",    "checkpoints/multigame/exp2_A_random_init_seed42"),
    ("S2-B pretrained",     "checkpoints/multigame/exp2_B_pretrained_init_seed42"),
    ("S2-C bc_init",        "checkpoints/multigame/exp2_C_bc_init_seed42"),
]


def eval_episodes(model: AuxDQN | FedDuelingDQN, env_factory, n: int) -> tuple[float, float]:
    """Return (mean, std) reward across n greedy episodes."""
    rewards: list[float] = []
    for _ in range(n):
        env = env_factory()
        obs, _ = env.reset()
        total = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, _ = env.step(action)
            total += float(r)
            done = terminated or truncated
        rewards.append(total)
        env.close()
    return float(np.mean(rewards)), float(np.std(rewards))


def load_aux_dqn(ckpt: Path):
    """Load Stage-1 checkpoint; fall back to plain DQN if ghost_aux_head is absent."""
    from stable_baselines3 import DQN
    try:
        return AuxDQN.load(str(ckpt), device="cpu")
    except RuntimeError:
        # Checkpoint was saved without ghost_aux_head (plain CnnPolicy run).
        return DQN.load(str(ckpt), device="cpu")


def load_fed_dqn(ckpt: Path) -> FedDuelingDQN:
    return FedDuelingDQN.load(str(ckpt), device="cpu")


def _bar(score: float, reference: float, width: int = 20) -> str:
    """Simple ASCII bar relative to a reference score."""
    ratio = min(score / max(reference, 1.0), 2.0)
    filled = int(ratio * width / 2)
    return "[" + "#" * filled + "." * (width - filled) + f"] {ratio*100:.0f}% of HB"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=5)
    args = parser.parse_args()
    n = args.n_episodes

    results: dict[str, dict[str, float]] = {}

    # ── Stage 1 ──────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  STAGE 1  AuxDQN + TemporalCNN  (MsPacman only)")
    print(f"{'='*65}")
    print(f"  {'Run':<25} {'Mean':>8}  {'Std':>7}  Progress vs HB=6952")
    print(f"  {'-'*60}")

    for label, rel_path in STAGE1:
        ckpt = ROOT / rel_path
        if not ckpt.exists():
            print(f"  {label:<25} {'MISSING':>8}")
            continue
        model = load_aux_dqn(ckpt)
        mean, std = eval_episodes(
            model,
            lambda: make_mspacman_env(n_stack=4, seed=0),
            n,
        )
        bar = _bar(mean, SOTA["mspacman"]["human_baseline"])
        print(f"  {label:<25} {mean:>8.1f}  ±{std:>5.1f}  {bar}")
        results[label] = {"mspacman": mean}

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  STAGE 2  FedDuelingDQN + FedAvg  (3 games)")
    print(f"{'='*65}")

    for game_key, game_id in GAMES.items():
        hb = SOTA[game_key]["human_baseline"]
        print(f"\n  [{game_key.upper()}]  Human Baseline={hb:,}")
        print(f"  {'Run':<25} {'Mean':>8}  {'Std':>7}  Progress vs HB")
        print(f"  {'-'*60}")

        for label, rel_dir in STAGE2_DIRS:
            ckpt = ROOT / rel_dir / GAME_ZIP[game_key]
            if not ckpt.exists():
                print(f"  {label:<25} {'MISSING':>8}")
                continue
            model = load_fed_dqn(ckpt)
            mean, std = eval_episodes(
                model,
                lambda gid=game_id: make_atari_env(gid, n_stack=4, seed=0),
                n,
            )
            bar = _bar(mean, hb)
            print(f"  {label:<25} {mean:>8.1f}  ±{std:>5.1f}  {bar}")
            if label not in results:
                results[label] = {}
            results[label][game_key] = mean

    # ── SOTA reference table ──────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  SOTA REFERENCE")
    print(f"{'='*65}")
    ref_rows = [
        ("Random",         307,      164,       0),
        ("DQN 2015",       2_311,    10_596,    380),
        ("Rainbow 2017",   6_283,    33_818,    5_732),
        ("Agent57 2020",   7_342,    28_657,    1_602),
        ("BBF 2023",       11_573,   "—",       "—"),
        ("GDI 2021",       "—",      351_200,   "—"),
        ("Human Baseline", 6_952,    13_455,    1_188),
    ]
    print(f"  {'Model':<18} {'MsPacman':>10} {'Qbert':>10} {'Venture':>9}")
    print(f"  {'-'*50}")
    for row in ref_rows:
        label, ms, qb, vt = row
        ms_s = f"{ms:,}" if isinstance(ms, int) else ms
        qb_s = f"{qb:,}" if isinstance(qb, int) else qb
        vt_s = f"{vt:,}" if isinstance(vt, int) else vt
        print(f"  {label:<18} {ms_s:>10} {qb_s:>10} {vt_s:>9}")

    print()


if __name__ == "__main__":
    main()
