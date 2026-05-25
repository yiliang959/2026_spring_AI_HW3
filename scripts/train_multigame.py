"""Federated multi-game training on MsPacman, Qbert, and Venture.

Supports FedDuelingDQN (DQN + Dueling) and FedPPO (PPO + FedProx).
CNN encoder weights are averaged via FedAvg after each round; heads are NOT shared.

Usage:
  python scripts/train_multigame.py --experiment exp1_fl_baseline --group B --seed 42
  python scripts/train_multigame.py --experiment exp2_init_compare --group C --seed 123
  python scripts/train_multigame.py --experiment exp4_fedppo --group B --seed 42
  # smoke test (5k total steps):
  python scripts/train_multigame.py --experiment exp4_fedppo --group B --seed 42 \\
      --total-timesteps 5000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from ai_rl.agents.fed_dqn import FedDuelingDQN
from ai_rl.agents.fed_ppo import FedPPO
from ai_rl.envs.atari import make_atari_env
from ai_rl.fl.aggregator import fed_avg
from ai_rl.fl.config import FLConfig, GameClientConfig, load_fl_config
from ai_rl.models.atari_cnn import MsPacmanCNN
from ai_rl.models.impala_cnn import ImpalaCNN
from ai_rl.utils.notify import send_telegram
from ai_rl.utils.training import Algorithm

_EXPERIMENT_FILES: dict[str, str] = {
    "exp1_fl_baseline": "exp1_fl_baseline.yaml",
    "exp2_init_compare": "exp2_init_compare.yaml",
    "exp3_agg_freq": "exp3_agg_freq.yaml",
    "exp4_fedppo": "exp4_fedppo.yaml",
}
_GROUP_ORDER = ["A", "B", "C", "D"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Federated Dueling DQN on multi-game Atari."
    )
    parser.add_argument(
        "--experiment", choices=list(_EXPERIMENT_FILES), required=True
    )
    parser.add_argument("--group", required=True, help="Variant group letter (A, B, C …)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--config-dir", type=Path, default=Path("configs/multigame")
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total_timesteps (useful for smoke tests)",
    )
    return parser.parse_args()


def _load_variant(config_dir: Path, experiment: str, group: str) -> dict[str, Any]:
    """Return the group dict from the experiment YAML list."""
    yaml_path = config_dir / _EXPERIMENT_FILES[experiment]
    variants: list[dict[str, Any]] = yaml.safe_load(yaml_path.read_text()) or []
    idx = _GROUP_ORDER.index(group.upper())
    if idx >= len(variants):
        raise ValueError(f"Group {group!r} not found in {yaml_path}")
    return variants[idx]


def _build_client(
    client_cfg: GameClientConfig,
    config: FLConfig,
    seed: int,
) -> FedDuelingDQN | FedPPO:
    """Construct one FL client (FedDuelingDQN or FedPPO) for a single game."""
    if config.algorithm == Algorithm.PPO:
        return _build_ppo_client(client_cfg, config, seed)
    return _build_dqn_client(client_cfg, config, seed)


def _build_dqn_client(
    client_cfg: GameClientConfig,
    config: FLConfig,
    seed: int,
) -> FedDuelingDQN:
    train_env = DummyVecEnv(
        [lambda gc=client_cfg: make_atari_env(gc.game_id, n_stack=config.n_stack)]
    )
    dqn = config.dqn
    return FedDuelingDQN(
        "CnnPolicy",
        train_env,
        policy_kwargs={
            "features_extractor_class": MsPacmanCNN,
            "features_extractor_kwargs": {"features_dim": config.features_dim},
            "net_arch": [],
        },
        buffer_size=dqn.buffer_size,
        learning_rate=dqn.learning_rate,
        batch_size=dqn.batch_size,
        gamma=dqn.gamma,
        target_update_interval=dqn.target_update_interval,
        exploration_fraction=dqn.exploration_fraction,
        exploration_initial_eps=dqn.exploration_initial_eps,
        exploration_final_eps=dqn.exploration_final_eps,
        learning_starts=dqn.learning_starts,
        train_freq=dqn.train_freq,
        optimize_memory_usage=dqn.optimize_memory_usage,
        replay_buffer_kwargs={"handle_timeout_termination": not dqn.optimize_memory_usage},
        tensorboard_log=config.log_dir,
        verbose=1,
        seed=seed,
        encoder_weight_path=client_cfg.encoder_weight_path,
    )


def _build_ppo_client(
    client_cfg: GameClientConfig,
    config: FLConfig,
    seed: int,
) -> FedPPO:
    n_envs = max(1, config.num_envs)
    if n_envs > 1:
        train_env = SubprocVecEnv(
            [
                lambda gc=client_cfg, r=i: make_atari_env(gc.game_id, n_stack=config.n_stack, seed=seed + r)
                for i in range(n_envs)
            ]
        )
    else:
        train_env = DummyVecEnv(
            [lambda gc=client_cfg: make_atari_env(gc.game_id, n_stack=config.n_stack)]
        )
    ppo = config.ppo
    return FedPPO(
        "CnnPolicy",
        train_env,
        policy_kwargs={
            "features_extractor_class": ImpalaCNN,
            "features_extractor_kwargs": {"features_dim": config.features_dim},
        },
        learning_rate=ppo.learning_rate,
        n_steps=ppo.n_steps,
        batch_size=ppo.batch_size,
        n_epochs=ppo.n_epochs,
        gamma=ppo.gamma,
        gae_lambda=ppo.gae_lambda,
        clip_range=ppo.clip_range,
        ent_coef=ppo.ent_coef,
        vf_coef=ppo.vf_coef,
        max_grad_norm=ppo.max_grad_norm,
        tensorboard_log=config.log_dir,
        verbose=1,
        seed=seed,
        encoder_weight_path=client_cfg.encoder_weight_path,
        proximal_mu=config.mu,
    )


def _run_eval(
    model: FedDuelingDQN | FedPPO,
    game_id: str,
    n_stack: int,
    n_episodes: int,
) -> float:
    """Return mean episode reward from a greedy evaluation rollout."""
    eval_env = DummyVecEnv([lambda gid=game_id: make_atari_env(gid, n_stack=n_stack)])
    mean_reward, _ = evaluate_policy(
        model, eval_env, n_eval_episodes=n_episodes, deterministic=True
    )
    eval_env.close()
    return float(mean_reward)


def train(config: FLConfig, seed: int, run_name: str) -> None:
    """Execute the full federated training loop."""
    n_rounds = max(1, config.total_timesteps // config.agg_freq)
    clients = [_build_client(c, config, seed) for c in config.clients]
    global_weights: dict | None = None

    print(
        f"[FL] {run_name} | algo={config.algorithm.value} | "
        f"games={[c.game_id for c in config.clients]} | "
        f"rounds={n_rounds} | agg_freq={config.agg_freq} | mu={config.mu} | seed={seed}"
    )

    for round_idx in range(n_rounds):
        is_first_round = round_idx == 0
        steps_done = (round_idx + 1) * config.agg_freq

        # ── FedProx: broadcast global encoder before local training ──────
        # Round 0: no global reference yet, no proximal constraint applied.
        if global_weights is not None:
            for client in clients:
                if hasattr(client, "set_global_encoder_weights"):
                    client.set_global_encoder_weights(global_weights)

        # ── Phase 1: each client trains for agg_freq more steps ──────────
        for client, client_cfg in zip(clients, config.clients):
            safe_game = client_cfg.game_id.replace("/", "_").replace("-", "_")
            print(
                f"[FL] Round {round_idx + 1}/{n_rounds} | "
                f"{client_cfg.game_id} | steps → {steps_done}"
            )
            client.learn(
                total_timesteps=config.agg_freq,
                reset_num_timesteps=is_first_round,
                tb_log_name=f"{run_name}_{safe_game}",
                progress_bar=False,
            )

        # ── Phase 2: FedAvg on CNN encoder weights ────────────────────────
        global_weights = fed_avg([c.get_encoder_weights() for c in clients])
        for client in clients:
            client.set_encoder_weights(global_weights)
        print(f"[FL] Round {round_idx + 1} | FedAvg applied")

        # ── Periodic evaluation ───────────────────────────────────────────
        if steps_done % config.eval_freq == 0:
            for client, client_cfg in zip(clients, config.clients):
                mean_r = _run_eval(client, client_cfg.game_id, config.n_stack, config.eval_episodes)
                print(
                    f"[eval] {client_cfg.game_id} @ {steps_done} steps | "
                    f"mean_reward={mean_r:.1f}"
                )

        # ── Periodic checkpointing ────────────────────────────────────────
        if steps_done % config.checkpoint_freq == 0:
            ckpt_dir = Path(config.checkpoint_dir) / run_name
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            for client, client_cfg in zip(clients, config.clients):
                safe_game = client_cfg.game_id.replace("/", "_").replace("-", "_")
                client.save(str(ckpt_dir / f"{safe_game}_step{steps_done}"))

    # ── Save final models ─────────────────────────────────────────────────
    final_dir = Path(config.checkpoint_dir) / run_name
    final_dir.mkdir(parents=True, exist_ok=True)
    for client, client_cfg in zip(clients, config.clients):
        safe_game = client_cfg.game_id.replace("/", "_").replace("-", "_")
        save_path = str(final_dir / f"{safe_game}_final")
        client.save(save_path)
        print(f"[FL] Saved → {save_path}.zip")

    for client in clients:
        client.get_env().close()


def main() -> None:
    """Parse args, load config, and launch federated training."""
    args = _parse_args()
    variant = _load_variant(args.config_dir, args.experiment, args.group)
    config = load_fl_config(args.config_dir / "base.yaml", variant)

    if args.total_timesteps is not None:
        config = config.model_copy(update={"total_timesteps": args.total_timesteps})

    run_name = f"{config.experiment_name}_seed{args.seed}"
    try:
        train(config, args.seed, run_name)
        send_telegram(f"✅ <b>{run_name}</b> done")
    except Exception as exc:
        send_telegram(f"❌ <b>{run_name}</b> failed\n{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
