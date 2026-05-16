"""Train Behavioral Cloning models for Atari games using the JAT dataset.

Produces CNN encoder weights (data/bc_weights/{game}_cnn.pt) for use as
warm-start initialization in Stage 2 Federated Dueling DQN experiments.

Usage examples:
  python scripts/train_bc.py --game mspacman
  python scripts/train_bc.py --game all --epochs 30 --batch-size 512
  python scripts/train_bc.py --game qbert --max-episodes 50  # quick debug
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


def train_one(args: argparse.Namespace, game: str) -> dict:
    print(f"\n{'='*60}")
    print(f" BC Training: {game.upper()}")
    print(f"{'='*60}")

    trainer = BCTrainer(
        game=game,
        data_dir=args.data_dir,
        n_stack=args.n_stack,
        features_dim=args.features_dim,
        batch_size=args.batch_size,
        lr=args.lr,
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
