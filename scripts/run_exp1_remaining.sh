#!/bin/bash
# Run remaining Exp 1 groups (B, C, D) sequentially.
# 1A is already complete. 1B seed42 is being re-run from scratch (penalty -20).
# Launch via: tmux new-session -d -s rl_exp1 "bash scripts/run_exp1_remaining.sh"

set -e

PROJ="/home/yiliang/liang/AI_RL"
LOG="$PROJ/exp1_remaining.log"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate AI_RL
cd "$PROJ"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== Exp 1 remaining runs start ==="
log "Groups: B (death -20), C (ghost +50), D (combined)"
log "Seeds: 42 123 777"
log "Buffer: 300k | final_eps: 0.05"

# --- Group B: death penalty -20 ---
for seed in 42 123 777; do
    log "--- Starting exp1_B seed=$seed ---"
    python scripts/train_mspacman.py \
        --experiment exp1_reward_shaping \
        --group B \
        --seed "$seed" \
        2>&1 | tee -a "$LOG"
    log "--- Finished exp1_B seed=$seed ---"
done

# --- Group C: ghost bonus +50 ---
for seed in 42 123 777; do
    log "--- Starting exp1_C seed=$seed ---"
    python scripts/train_mspacman.py \
        --experiment exp1_reward_shaping \
        --group C \
        --seed "$seed" \
        2>&1 | tee -a "$LOG"
    log "--- Finished exp1_C seed=$seed ---"
done

# --- Group D: combined death -20 + ghost +50 ---
for seed in 42 123 777; do
    log "--- Starting exp1_D seed=$seed ---"
    python scripts/train_mspacman.py \
        --experiment exp1_reward_shaping \
        --group D \
        --seed "$seed" \
        2>&1 | tee -a "$LOG"
    log "--- Finished exp1_D seed=$seed ---"
done

log "=== All exp1 remaining runs complete ==="
