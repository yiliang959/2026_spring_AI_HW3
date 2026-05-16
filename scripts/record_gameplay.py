"""Record gameplay video from a trained MsPacman checkpoint.

Usage:
    python scripts/record_gameplay.py --group B --seed 42 --episodes 3
    python scripts/record_gameplay.py --group A --seed 777 --checkpoint best_model
    python scripts/record_gameplay.py --list-checkpoints --group B --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

VARIANT_MAP = {
    "A": ("exp1_A_baseline", None, None),
    "B": ("exp1_B_death_penalty", -20.0, 0.0),
    "C": ("exp1_C_ghost_bonus", 0.0, 50.0),
    "D": ("exp1_D_combined", -20.0, 50.0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record MsPacman gameplay to mp4.")
    parser.add_argument("--group", choices=list(VARIANT_MAP), default="B", help="Variant group (A/B/C/D)")
    parser.add_argument("--seed", type=int, default=42, help="Seed (42, 123, 777)")
    parser.add_argument(
        "--checkpoint",
        default="best_model",
        help="Checkpoint name without .zip (e.g. best_model, final_model, model_500000_steps)",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to record")
    parser.add_argument("--output-dir", type=Path, default=Path("videos/mspacman"), help="Output directory")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/mspacman"))
    parser.add_argument("--list-checkpoints", action="store_true", help="List available checkpoints and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    variant_name, death_penalty, ghost_bonus = VARIANT_MAP[args.group]
    run_name = f"{variant_name}_seed{args.seed}"
    ckpt_dir = args.checkpoint_dir / run_name

    if args.list_checkpoints:
        print(f"Checkpoints in {ckpt_dir}:")
        for f in sorted(ckpt_dir.glob("*.zip")):
            print(f"  {f.stem}")
        return

    ckpt_path = ckpt_dir / f"{args.checkpoint}.zip"
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        print("Use --list-checkpoints to see available checkpoints.")
        sys.exit(1)

    from stable_baselines3 import DQN

    from ai_rl.envs.mspacman import build_shaping, make_mspacman_env

    output_dir = args.output_dir / run_name / args.checkpoint
    output_dir.mkdir(parents=True, exist_ok=True)

    shaping = build_shaping(death_penalty or 0.0, ghost_bonus or 0.0)
    env = make_mspacman_env(
        n_stack=4,
        shaping=shaping,
        render_mode="rgb_array",
        video_folder=str(output_dir),
        episode_trigger=lambda e: True,  # record every episode
    )

    print(f"Loading checkpoint: {ckpt_path}")
    model = DQN.load(str(ckpt_path), env=env)

    print(f"Recording {args.episodes} episodes → {output_dir}")
    rewards: list[float] = []
    obs, _ = env.reset()
    episode = 0
    total_reward = 0.0

    while episode < args.episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)

        if terminated or truncated:
            ep_reward = info.get("episode", {}).get("r", total_reward)
            ep_len = info.get("episode", {}).get("l", 0)
            rewards.append(float(ep_reward))
            print(f"  Episode {episode + 1}: reward={ep_reward:.0f}, length={ep_len}")
            total_reward = 0.0
            episode += 1
            if episode < args.episodes:
                obs, _ = env.reset()

    env.close()

    print(f"\nMean reward: {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
    print(f"Videos saved to: {output_dir.resolve()}")
    print("\nVideo files:")
    for f in sorted(output_dir.glob("*.mp4")):
        size_mb = f.stat().st_size / 1024 / 1024
        print(f"  {f.name}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
