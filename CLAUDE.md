# chiller_rl — Claude Code Instructions

## Project Overview

Reinforcement learning system for optimizing chiller/HVAC plant operations. The agent observes system state (temperatures, pressures, loads) and outputs setpoint commands to minimize energy consumption while satisfying thermal constraints.

## Directory Layout

```
src/chiller_rl/
  envs/        # gymnasium-compatible environments (plant simulators)
  agents/      # RL algorithm implementations (SAC, PPO, etc.)
  models/      # neural network architectures (actor, critic, encoder)
  utils/       # shared helpers (logging, math, config loading)
configs/       # YAML experiment configs (hyperparameters, env params)
scripts/       # train.py, eval.py, sweep.py — entry points
tests/         # pytest suite
notebooks/     # analysis & visualization (never import from src directly)
```

## Code Style

- **Formatter**: ruff format — line-length 100, double quotes. Run `make format` before committing.
- **Linter**: ruff check — rules E, W, F, I, N, UP, B, SIM enabled. Run `make lint`.
- **Type hints**: required on all public functions and methods. Use `from __future__ import annotations` for forward refs.
- **Configs**: use `dataclasses` or `pydantic.BaseModel` for structured config objects — no raw `dict` passing between modules.
- **No mutable defaults**: never use `def f(x: list = [])` — use `None` sentinel and assign inside.

## Comment Rules

- **Public API**: one-line Google-style docstring only — describe *what it returns*, not how.
  ```python
  def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
      """Apply action and return (obs, reward, terminated, truncated, info)."""
  ```
- **Private helpers**: no docstring needed.
- **Inline comments**: only for non-obvious math, algorithmic invariants, or third-party workarounds. Never restate what the line does.
  ```python
  # log-sum-exp trick for numerical stability
  log_prob = logits - logits.logsumexp(dim=-1, keepdim=True)
  ```
- **Hyperparameter rationale**: goes in the YAML config file as a comment, not in source code.

## Testing

Markers: `unit`, `integration`, `slow`. Every new env or agent must have at least one `unit` test.

```bash
make test       # runs pytest -m "not slow" (fast CI suite)
make test-all   # runs full suite including slow training tests
```

Tests go in `tests/` mirroring the `src/chiller_rl/` structure.

## Common Commands

```bash
make install    # pip install -e ".[dev]"
make format     # ruff format .
make lint       # ruff check . --fix
make typecheck  # mypy src/
make test       # pytest -m "not slow"
make train      # python scripts/train.py
make eval       # python scripts/eval.py
make clean      # remove caches and build artifacts
```

## What Claude Must NOT Do

- Add abstract base classes, protocols, or inheritance hierarchies unless the task explicitly calls for polymorphism.
- Skip type annotations to "keep things simple."
- Insert `# TODO` placeholders without a description of the concrete next step.
- Add `logging.basicConfig` or root logger configuration inside library code (only in `scripts/`).
- Commit changes to `configs/` as part of a code fix — config changes are intentional experiments.

## Dependencies (reference)

Core: `torch`, `gymnasium`, `numpy`, `pydantic`
RL extras: `stable-baselines3` or custom implementations in `agents/`
Experiment tracking: `wandb` or `mlflow` (one per project, configured in YAML)
Dev: `ruff`, `mypy`, `pytest`, `pytest-cov`
