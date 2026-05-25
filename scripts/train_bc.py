"""Train Behavioral Cloning models for Atari games using the JAT dataset.

Produces CNN encoder weights (data/bc_weights/{game}_cnn.pt) for use as
warm-start initialization in Stage 2 Federated Dueling DQN experiments.

Usage examples:
  python scripts/train_bc.py --game mspacman
  python scripts/train_bc.py --game all --epochs 30 --batch-size 512
  python scripts/train_bc.py --game qbert --max-episodes 50  # quick debug
  python scripts/train_bc.py --game all --per-game-config     # recommended tuned HPs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure src is on the Python path when running directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_rl.agents.bc_trainer import BCTrainer
from ai_rl.utils.jat_dataset import GAME_N_ACTIONS

# Per-game tuned hyperparameters addressing observed overfitting patterns.
# mspacman: mild dropout only — already converges well at lr=1e-3.
# qbert: stronger regularisation to close the 11% train/val gap.
# venture: lower lr + max regularisation; data quality limits the ceiling.
PER_GAME_CONFIG: dict[str, dict] = {
    "mspacman": dict(lr=1e-3, dropout=0.2, weight_decay=1e-4, label_smoothing=0.0),
    "qbert":    dict(lr=5e-4, dropout=0.3, weight_decay=1e-4, label_smoothing=0.1),
    "venture":  dict(lr=3e-4, dropout=0.3, weight_decay=1e-4, label_smoothing=0.1),
}


def train_one(args: argparse.Namespace, game: str) -> dict:
    print(f"\n{'='*60}")
    print(f" BC Training: {game.upper()}")
    print(f"{'='*60}")

    if args.per_game_config:
        cfg = PER_GAME_CONFIG[game]
        lr = cfg["lr"]
        dropout = cfg["dropout"]
        weight_decay = cfg["weight_decay"]
        label_smoothing = cfg["label_smoothing"]
        print(f"[BC] {game}: per-game config — lr={lr} dropout={dropout} "
              f"weight_decay={weight_decay} label_smoothing={label_smoothing}")
    else:
        lr = args.lr
        dropout = args.dropout
        weight_decay = args.weight_decay
        label_smoothing = args.label_smoothing

    trainer = BCTrainer(
        game=game,
        data_dir=args.data_dir,
        n_stack=args.n_stack,
        features_dim=args.features_dim,
        batch_size=args.batch_size,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        label_smoothing=label_smoothing,
        use_cosine_lr=args.cosine_lr,
        val_fraction=args.val_fraction,
        device=args.device,
    )

    result = trainer.train(
        epochs=args.epochs,
        patience=args.patience,
        max_episodes=args.max_episodes,
    )

    out_path = Path(args.data_dir) / "bc_weights" / f"{game}_cnn.pt"
    trainer.save_encoder_weights(out_path)

    print(f"\n[BC] {game} best val accuracy: {result['best_val_acc']:.3f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train BC agents from JAT dataset and save CNN encoder weights"
    )
    parser.add_argument(
        "--game",
        choices=[*list(GAME_N_ACTIONS.keys()), "all"],
        default="all",
        help="Game to train (or 'all' to train all three)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory")
    parser.add_argument("--n-stack", type=int, default=4, help="Frame stack depth")
    parser.add_argument("--features-dim", type=int, default=512, help="CNN output feature dimension")
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Adam weight decay (L2)")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout before classification head")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="CrossEntropyLoss label smoothing")
    parser.add_argument("--cosine-lr", action="store_true", help="Use CosineAnnealingLR scheduler")
    parser.add_argument(
        "--per-game-config",
        action="store_true",
        help="Override lr/dropout/weight_decay/label_smoothing with per-game tuned values",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Validation split fraction")
    parser.add_argument("--max-episodes", type=int, default=None, help="Cap episodes (for debugging)")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device (auto-detected if omitted)")
    args = parser.parse_args()

    games = list(GAME_N_ACTIONS.keys()) if args.game == "all" else [args.game]
    summary: dict[str, dict] = {}

    for game in games:
        result = train_one(args, game)
        summary[game] = {
            "best_val_acc": result["best_val_acc"],
            "epochs_run": len(result["train_history"]),
        }

    print("\n" + "="*60)
    print(" BC Training Summary")
    print("="*60)
    for game, info in summary.items():
        acc_flag = "✓" if info["best_val_acc"] >= 0.60 else "⚠ (below 60% threshold)"
        print(f"  {game:12s}  val_acc={info['best_val_acc']:.3f}  epochs={info['epochs_run']}  {acc_flag}")

    results_path = Path(args.data_dir) / "bc_weights" / "bc_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
