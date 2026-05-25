"""Train a DQN or PPO agent on MsPacman.

Usage:
    python scripts/train_mspacman.py --experiment exp1_reward_shaping --group A --seed 42
    python scripts/train_mspacman.py --experiment exp1_reward_shaping --group A --seed 42 \\
        --total-timesteps 5000   # smoke test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

# ensure the package is importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_rl.agents.aux_dqn import AuxDQN
from ai_rl.envs.ghost_labels import ALERAMWrapper
from ai_rl.envs.mspacman import build_shaping, make_mspacman_env, make_mspacman_vec_env
from ai_rl.models.atari_cnn import MsPacmanCNN
from ai_rl.models.temporal_cnn import TemporalCNNEncoder
from ai_rl.utils.notify import send_telegram
from ai_rl.utils.training import Algorithm, Encoder, ExperimentConfig, load_experiment_config

EXPERIMENT_FILES: dict[str, str] = {
    "exp1_reward_shaping": "exp1_reward_shaping.yaml",
    "exp2_frame_stack": "exp2_frame_stack.yaml",
    "exp3_algo_compare": "exp3_algo_compare.yaml",
}

GROUP_ORDER = ["A", "B", "C", "D"]


def parse_args() -> argparse.Namespace:
    """Parse training CLI arguments."""
    parser = argparse.ArgumentParser(description="Train DQN/PPO on MsPacman.")
    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENT_FILES),
        required=True,
        help="Which experiment config to load",
    )
    parser.add_argument(
        "--group",
        required=True,
        help="Variant group letter (A, B, C, D)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("configs/mspacman"),
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total_timesteps (useful for smoke tests)",
    )
    return parser.parse_args()


def load_variant(config_dir: Path, experiment: str, group: str) -> dict[str, Any]:
    """Load and return the matching variant dict from the experiment YAML."""
    yaml_path = config_dir / EXPERIMENT_FILES[experiment]
    variants: list[dict[str, Any]] = yaml.safe_load(yaml_path.read_text()) or []
    idx = GROUP_ORDER.index(group.upper())
    if idx >= len(variants):
        raise ValueError(f"Group {group!r} not found in {yaml_path}")
    return variants[idx]


def build_model(config: ExperimentConfig, env: Any) -> Any:
    """Construct SB3 DQN/PPO with the configured encoder and optional ghost-aux head."""
    from stable_baselines3 import DQN, PPO

    if config.encoder == Encoder.TEMPORAL_GRU:
        policy_kwargs: dict[str, Any] = {
            "features_extractor_class": TemporalCNNEncoder,
            "features_extractor_kwargs": {
                "features_dim": config.features_dim,
                "gru_hidden": config.gru_hidden,
            },
        }
    else:
        policy_kwargs = {
            "features_extractor_class": MsPacmanCNN,
            "features_extractor_kwargs": {"features_dim": config.features_dim},
        }
    tb_log = config.log_dir

    if config.algorithm == Algorithm.DQN:
        if config.num_envs != 1:
            raise ValueError("DQN requires num_envs=1 (SB3 constraint)")
        # optimize_memory_usage and handle_timeout_termination are mutually exclusive in SB3.
        # optimize_memory_usage and handle_timeout_termination are mutually exclusive in SB3.
        rb_kwargs = {"handle_timeout_termination": not config.dqn.optimize_memory_usage}
        dqn_cls = AuxDQN if config.ghost_aux.enabled else DQN
        extra_kwargs: dict[str, Any] = {}
        if config.ghost_aux.enabled:
            extra_kwargs["ghost_aux_alpha"] = config.ghost_aux.alpha
        return dqn_cls(
            "CnnPolicy",
            env,
            policy_kwargs=policy_kwargs,
            buffer_size=config.dqn.buffer_size,
            learning_rate=config.dqn.learning_rate,
            batch_size=config.dqn.batch_size,
            gamma=config.dqn.gamma,
            target_update_interval=config.dqn.target_update_interval,
            exploration_fraction=config.dqn.exploration_fraction,
            exploration_initial_eps=config.dqn.exploration_initial_eps,
            exploration_final_eps=config.dqn.exploration_final_eps,
            learning_starts=config.dqn.learning_starts,
            train_freq=config.dqn.train_freq,
            optimize_memory_usage=config.dqn.optimize_memory_usage,
            replay_buffer_kwargs=rb_kwargs,
            tensorboard_log=tb_log,
            verbose=1,
            **extra_kwargs,
        )
    else:
        return PPO(
            "CnnPolicy",
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=config.ppo.learning_rate,
            n_steps=config.ppo.n_steps,
            batch_size=config.ppo.batch_size,
            n_epochs=config.ppo.n_epochs,
            gamma=config.ppo.gamma,
            gae_lambda=config.ppo.gae_lambda,
            clip_range=config.ppo.clip_range,
            ent_coef=config.ppo.ent_coef,
            vf_coef=config.ppo.vf_coef,
            max_grad_norm=config.ppo.max_grad_norm,
            tensorboard_log=tb_log,
            verbose=1,
        )


def build_callbacks(config: ExperimentConfig, run_name: str, eval_env: Any) -> list[Any]:
    """Build EvalCallback + CheckpointCallback."""
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

    n = max(config.num_envs, 1)
    eval_cb = EvalCallback(
        eval_env,
        n_eval_episodes=config.eval_episodes,
        eval_freq=max(config.eval_freq // n, 1),
        log_path=str(Path(config.log_dir) / run_name / "eval"),
        best_model_save_path=str(Path(config.checkpoint_dir) / run_name),
        deterministic=True,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(config.checkpoint_freq // n, 1),
        save_path=str(Path(config.checkpoint_dir) / run_name),
        name_prefix="model",
        save_replay_buffer=False,  # replay buffer at 300k capacity ≈ 8.5 GB, skip
    )
    return [eval_cb, ckpt_cb]


def train(config: ExperimentConfig, seed: int) -> None:
    """Run a single training run for one seed."""
    from stable_baselines3.common.vec_env import DummyVecEnv

    run_name = f"{config.experiment_name}_seed{seed}"
    shaping = build_shaping(config.death_penalty, config.ghost_bonus)

    use_ram = config.ghost_aux.enabled and config.algorithm == Algorithm.DQN

    def _make_train_env() -> Any:
        env = make_mspacman_env(n_stack=config.n_stack, shaping=shaping)
        return ALERAMWrapper(env) if use_ram else env

    if config.algorithm == Algorithm.DQN:
        train_env = DummyVecEnv([_make_train_env])
    else:
        train_env = make_mspacman_vec_env(
            n_envs=config.num_envs,
            n_stack=config.n_stack,
            shaping=shaping,
            seed=seed,
        )

    eval_env = DummyVecEnv([lambda: make_mspacman_env(n_stack=config.n_stack)])

    model = build_model(config, train_env)
    model.set_random_seed(seed)

    callbacks = build_callbacks(config, run_name, eval_env)

    print(f"[train] Starting run: {run_name}")
    print(f"[train] Algorithm: {config.algorithm.value}  encoder: {config.encoder.value}  n_stack: {config.n_stack}")
    print(f"[train] death_penalty: {config.death_penalty}  ghost_bonus: {config.ghost_bonus}")
    print(f"[train] ghost_aux: {config.ghost_aux.enabled}  alpha={config.ghost_aux.alpha}")
    print(f"[train] total_timesteps: {config.total_timesteps}")

    model.learn(
        total_timesteps=config.total_timesteps,
        callback=callbacks,
        tb_log_name=run_name,
        progress_bar=True,
    )

    final_path = Path(config.checkpoint_dir) / run_name / "final_model"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(final_path))
    print(f"[train] Saved final model → {final_path}.zip")

    train_env.close()
    eval_env.close()


def main() -> None:
    """Entry point: load config and launch training."""
    args = parse_args()

    variant = load_variant(args.config_dir, args.experiment, args.group)
    config = load_experiment_config(args.config_dir / "base.yaml", variant)

    if args.total_timesteps is not None:
        config = config.model_copy(update={"total_timesteps": args.total_timesteps})

    run_name = f"{config.experiment_name}_seed{args.seed}"
    try:
        train(config, args.seed)
        send_telegram(f"✅ <b>{run_name}</b> done")
    except Exception as exc:
        send_telegram(f"❌ <b>{run_name}</b> failed\n{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
