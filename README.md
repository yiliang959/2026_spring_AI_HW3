# 2026 Spring AI HW3 — Atari RL Experiments

Reinforcement learning experiments on Atari games, covering reward shaping, frame-stack ablations, algorithm comparison, and federated multi-game RL.

---

## Experiment Overview

### Stage 1 — MsPacman (DQN / PPO)

| ID | Config | Description |
|----|--------|-------------|
| Exp 1 | `configs/mspacman/exp1_reward_shaping.yaml` | Reward shaping variants (baseline / death penalty / ghost bonus) |
| Exp 2 | `configs/mspacman/exp2_frame_stack.yaml` | Frame-stack ablation (1 / 4 / 8 frames) |
| Exp 3 | `configs/mspacman/exp3_algo_compare.yaml` | DQN vs PPO algorithm comparison |

### Stage 2 — Federated Multi-game RL (MsPacman / Qbert / Venture)

| ID | Config | Description |
|----|--------|-------------|
| Exp 1 | `configs/multigame/exp1_fl_baseline.yaml` | FedDQN baseline (no FL vs FL) |
| Exp 2 | `configs/multigame/exp2_init_compare.yaml` | Initialization strategy comparison |
| Exp 3 | `configs/multigame/exp3_agg_freq.yaml` | Aggregation frequency ablation |
| Exp 4 | `configs/multigame/exp4_fedppo.yaml` | FedPPO + IMPALA CNN + FedProx |

---

## Directory Structure

```
src/ai_rl/
  agents/    # RL algorithms: DQN, PPO, FedDQN, FedPPO, BC trainer
  envs/      # Gymnasium-compatible Atari wrappers
  models/    # CNN architectures: Atari CNN, IMPALA CNN, Dueling head
  fl/        # Federated learning utilities: aggregator, FL config
  utils/     # Shared helpers: training loops, JAT dataset, notifications
configs/     # YAML experiment hyperparameters
scripts/     # Training, evaluation, and plotting entry points
tests/       # pytest suite (unit / integration / slow markers)
```

---

## Installation

```bash
pip install -e ".[dev,atari]"
# or
make install
```

Requires Python 3.10+, PyTorch 2.2+.

---

## Running Experiments

```bash
# Stage 1 — MsPacman
python scripts/train_mspacman.py --config configs/mspacman/exp1_reward_shaping.yaml

# Stage 2 — Federated multi-game
python scripts/train_multigame.py --config configs/multigame/exp4_fedppo.yaml

# Behavioral cloning pretraining
python scripts/train_bc.py --config configs/mspacman/base.yaml

# Evaluation
python scripts/eval_mspacman.py --config configs/mspacman/base.yaml

# Plot results
python scripts/plot_results.py
```

Shortcut via Makefile:

```bash
make train   # runs scripts/train.py with default config
make eval    # runs scripts/eval.py with default config
make test    # pytest -m "not slow"
make lint    # ruff check . --fix
make format  # ruff format .
```

---

## Notifications

Experiment-end Telegram notifications are supported via `src/ai_rl/utils/notify.py`.  
Create a `.env` file in the project root (never committed):

```
TELEGRAM_BOT_TOKEN=<your-token>
TELEGRAM_CHAT_ID=<your-chat-id>
```
