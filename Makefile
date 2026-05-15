.PHONY: install format lint typecheck test test-all train eval clean

# ── Setup ──────────────────────────────────────────────────────────────────
install:
	pip install -e ".[dev]"

# ── Code quality ───────────────────────────────────────────────────────────
format:
	ruff format .

lint:
	ruff check . --fix

typecheck:
	mypy src/

# ── Testing ────────────────────────────────────────────────────────────────
test:
	pytest -m "not slow"

test-all:
	pytest

test-cov:
	pytest --cov=chiller_rl --cov-report=term-missing -m "not slow"

# ── Training / Evaluation ──────────────────────────────────────────────────
train:
	python scripts/train.py

eval:
	python scripts/eval.py

# ── Cleanup ────────────────────────────────────────────────────────────────
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
