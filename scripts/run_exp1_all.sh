#!/bin/bash
# Run all Exp 1 groups (A, B, C, D) with the new architecture:
#   TemporalCNNEncoder (per-frame CNN + GRU) + AuxDQN ghost-direction auxiliary task
#   10M steps per run, 3 seeds each = 12 runs total (~8.5h/run, ~102h sequential)
#
# Launch via tmux:
#   tmux new-session -d -s rl_exp1_all "bash scripts/run_exp1_all.sh"

set -e

PROJ="/home/yiliang/liang/AI_RL"
LOG="$PROJ/exp1_all.log"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate AI_RL
cd "$PROJ"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== Exp 1 full re-run (TemporalGRU + GhostAux, 10M steps) ==="
log "Groups: A (baseline), B (death -20), C (ghost +50), D (combined)"
log "Seeds: 42 123 777"
log "Encoder: temporal_gru | ghost_aux: enabled | total_timesteps: 10M"

# --- Group A: baseline ---
for seed in 42 123 777; do
    log "--- Starting exp1_A seed=$seed ---"
    python scripts/train_mspacman.py \
        --experiment exp1_reward_shaping \
        --group A \
        --seed "$seed" \
        2>&1 | tee -a "$LOG"
    log "--- Finished exp1_A seed=$seed ---"
done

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

log "=== All exp1 runs complete ==="
