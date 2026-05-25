"""Behavioral Cloning trainer for Atari CNN encoder warm-start.

Trains a MsPacmanCNN encoder + linear classification head on expert
(observation, action) pairs from the JAT dataset. Only the CNN encoder
weights are saved — the classification head is discarded, as the encoder
is the only artifact needed for Stage 2 Dueling DQN initialization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split

from ai_rl.models.atari_cnn import MsPacmanCNN
from ai_rl.utils.jat_dataset import GAME_N_ACTIONS, JATBCDataset


class BCModel(nn.Module):
    """CNN encoder + linear classification head for BC pre-training."""

    def __init__(
        self, n_stack: int, n_actions: int, features_dim: int = 512, dropout: float = 0.0
    ) -> None:
        super().__init__()
        # Build a dummy observation space so MsPacmanCNN can infer flat size
        obs_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(n_stack, 84, 84),
            dtype=np.float32,
        )
        self.encoder = MsPacmanCNN(obs_space, features_dim=features_dim)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(features_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return logits over actions given stacked observation."""
        return self.head(self.encoder(obs))


class BCTrainer:
    """Train a BC model and extract the CNN encoder weights.

    Args:
        game: Game name ("mspacman", "qbert", "venture").
        data_dir: Root data directory containing jat/{game}/ subdirectory.
        n_stack: Frame stack depth — must match Stage 2 DQN n_stack.
        features_dim: CNN output feature dimension.
        batch_size: Training batch size.
        lr: Adam learning rate.
        weight_decay: L2 regularisation coefficient for Adam.
        dropout: Dropout probability applied before the classification head.
        label_smoothing: Label smoothing factor for CrossEntropyLoss.
        use_cosine_lr: Enable CosineAnnealingLR scheduler.
        val_fraction: Fraction of data held out for validation.
        device: PyTorch device string or None for auto-detection.
    """

    def __init__(
        self,
        game: str,
        data_dir: str | Path,
        n_stack: int = 4,
        features_dim: int = 512,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        dropout: float = 0.0,
        label_smoothing: float = 0.0,
        use_cosine_lr: bool = False,
        val_fraction: float = 0.1,
        device: str | None = None,
    ) -> None:
        self.game = game
        self.data_dir = Path(data_dir)
        self.n_stack = n_stack
        self.features_dim = features_dim
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.label_smoothing = label_smoothing
        self.use_cosine_lr = use_cosine_lr
        self.val_fraction = val_fraction
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        n_actions = GAME_N_ACTIONS[game]
        self.model = BCModel(n_stack, n_actions, features_dim, dropout=dropout).to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def _build_loaders(self, max_episodes: int | None = None) -> tuple[DataLoader, DataLoader]:
        dataset = JATBCDataset(
            game=self.game,
            data_dir=self.data_dir,
            max_episodes=max_episodes,
        )
        n_val = max(1, int(len(dataset) * self.val_fraction))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(dataset, [n_train, n_val])
        # num_workers=0: single-process loading avoids forking 2 extra ~2 GB RSS
        # processes that would compete with concurrent DQN training for RAM.
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, num_workers=0)
        return train_loader, val_loader

    def _run_epoch(self, loader: DataLoader) -> tuple[float, float]:
        """Return (mean_loss, accuracy) for one pass over loader."""
        total_loss = 0.0
        correct = 0
        total = 0
        for obs, actions in loader:
            obs = obs.to(self.device)
            actions = actions.to(self.device)
            logits = self.model(obs)
            loss = self.criterion(logits, actions)
            if self.model.training:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            total_loss += loss.item() * len(actions)
            correct += (logits.argmax(dim=1) == actions).sum().item()
            total += len(actions)
        return total_loss / total, correct / total

    def train(
        self,
        epochs: int = 50,
        patience: int = 10,
        max_episodes: int | None = None,
    ) -> dict[str, Any]:
        """Train BC model with early stopping on validation accuracy.

        Returns:
            Dict with keys "best_val_acc", "train_history", "val_history".
        """
        train_loader, val_loader = self._build_loaders(max_episodes=max_episodes)
        print(
            f"[BC] {self.game} | device={self.device} | "
            f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} samples"
        )

        scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs) if self.use_cosine_lr else None

        best_val_acc = 0.0
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        train_history: list[dict] = []
        val_history: list[dict] = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            t_loss, t_acc = self._run_epoch(train_loader)
            self.model.eval()
            with torch.no_grad():
                v_loss, v_acc = self._run_epoch(val_loader)

            if scheduler is not None:
                scheduler.step()

            train_history.append({"epoch": epoch, "loss": t_loss, "acc": t_acc})
            val_history.append({"epoch": epoch, "loss": v_loss, "acc": v_acc})
            print(
                f"  epoch {epoch:3d}/{epochs} | "
                f"train loss={t_loss:.4f} acc={t_acc:.3f} | "
                f"val loss={v_loss:.4f} acc={v_acc:.3f}"
            )

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  [BC] Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                    break

        # Restore best checkpoint
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_val_acc": best_val_acc,
            "train_history": train_history,
            "val_history": val_history,
        }

    def save_encoder_weights(self, out_path: str | Path) -> None:
        """Save only the CNN encoder weights (discard BC head).

        Args:
            out_path: Destination .pt file, e.g. data/bc_weights/mspacman_cnn.pt.
        """
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        encoder_state = self.model.encoder.state_dict()
        torch.save(encoder_state, out_path)
        print(f"[BC] Encoder weights saved to {out_path} ({len(encoder_state)} tensors)")
