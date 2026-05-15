"""Evaluate a saved DQN/PPO agent on MsPacman (greedy policy, epsilon=0).

Usage:
    python scripts/eval_mspacman.py \\
        --model-path checkpoints/mspacman/exp1_A_baseline_seed42/final_model.zip \\
        --experiment exp1_reward_shaping --group A \\
        --n-episodes 10 --seed 42 --video-dir videos/eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chiller_rl.envs.mspacman import make_mspacman_env
from chiller_rl.utils.training import Algorithm, ExperimentConfig, load_experiment_config

EXPERIMENT_FILES: dict[str, str] = {
    "exp1_reward_shaping": "exp1_reward_shaping.yaml",
    "exp2_frame_stack": "exp2_frame_stack.yaml",
    "exp3_algo_compare": "exp3_algo_compare.yaml",
}

GROUP_ORDER = ["A", "B", "C", "D"]


def parse_args() -> argparse.Namespace:
    """Parse evaluation CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a trained MsPacman agent.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to .zip checkpoint")
    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENT_FILES),
        required=True,
    )
    parser.add_argument("--group", required=True)
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config-dir", type=Path, default=Path("configs/mspacman"))
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=None,
        help="Save video to this directory (records every episode)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Write eval_results.json here"
    )
    return parser.parse_args()


def load_config(config_dir: Path, experiment: str, group: str) -> ExperimentConfig:
    """Load ExperimentConfig for the specified variant."""
    yaml_path = config_dir / EXPERIMENT_FILES[experiment]
    variants: list[dict[str, Any]] = yaml.safe_load(yaml_path.read_text()) or []
    idx = GROUP_ORDER.index(group.upper())
    variant = variants[idx]
    return load_experiment_config(config_dir / "base.yaml", variant)


def collect_metrics(
    model: Any,
    env: Any,
    n_episodes: int,
) -> dict[str, float]:
    """Run greedy episodes and return per-episode stats."""
    rewards: list[float] = []
    steps_list: list[int] = []
    ghost_kills_list: list[int] = []
    deaths_list: list[int] = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_reward, ep_steps, ep_ghosts, ep_deaths = 0.0, 0, 0, 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            ep_steps += 1
            ep_ghosts += int(info.get("ghost_kill", False))
            ep_deaths += int(info.get("death", False))
            done = terminated or truncated
        rewards.append(ep_reward)
        steps_list.append(ep_steps)
        ghost_kills_list.append(ep_ghosts)
        deaths_list.append(ep_deaths)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_survival_steps": float(np.mean(steps_list)),
        "mean_ghost_kills": float(np.mean(ghost_kills_list)),
        "mean_deaths": float(np.mean(deaths_list)),
        "n_episodes": n_episodes,
    }


def print_summary(metrics: dict[str, float], run_label: str) -> None:
    """Print a compact results table."""
    print(f"\n{'=' * 50}")
    print(f"  Eval: {run_label}")
    print(f"{'=' * 50}")
    print(f"  Episodes        : {int(metrics['n_episodes'])}")
    print(f"  Mean reward     : {metrics['mean_reward']:.1f} ± {metrics['std_reward']:.1f}")
    print(f"  Max reward      : {metrics['max_reward']:.1f}")
    print(f"  Mean surv. steps: {metrics['mean_survival_steps']:.1f}")
    print(f"  Mean ghost kills: {metrics['mean_ghost_kills']:.2f}")
    print(f"  Mean deaths     : {metrics['mean_deaths']:.2f}")
    print(f"{'=' * 50}\n")


def evaluate(
    model_path: Path,
    config: ExperimentConfig,
    n_episodes: int = 10,
    seed: int = 42,
    video_dir: Path | None = None,
) -> dict[str, float]:
    """Load model, run greedy evaluation, and return metrics dict."""
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    env = make_mspacman_env(
        n_stack=config.n_stack,
        seed=seed,
        video_folder=str(video_dir) if video_dir is not None else None,
        episode_trigger=lambda _: True,  # record all eval episodes
    )

    algo_class = DQN if config.algorithm == Algorithm.DQN else PPO
    model = algo_class.load(str(model_path), env=DummyVecEnv([lambda: env]))

    if config.algorithm == Algorithm.DQN:
        model.exploration_rate = 0.0  # type: ignore[attr-defined]

    metrics = collect_metrics(model, env, n_episodes)
    return metrics


def main() -> None:
    """Entry point: evaluate and print results."""
    args = parse_args()
    config = load_config(args.config_dir, args.experiment, args.group)

    metrics = evaluate(
        model_path=args.model_path,
        config=config,
        n_episodes=args.n_episodes,
        seed=args.seed,
        video_dir=args.video_dir,
    )

    run_label = f"{args.experiment}/{args.group.upper()} seed={args.seed}"
    print_summary(metrics, run_label)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.output_dir / "eval_results.json"
        out_path.write_text(json.dumps(metrics, indent=2))
        print(f"[eval] Results written → {out_path}")


if __name__ == "__main__":
    main()
