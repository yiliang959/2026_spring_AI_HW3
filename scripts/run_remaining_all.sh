#!/bin/bash
# All remaining experiments:
#   MultiGame Exp1 (5 missing runs) → MultiGame Exp3 (9 runs)
#   MsPacman Exp2 (9 runs) → MsPacman Exp3 (6 runs)
# Est. total: ~70h sequential on single GPU
#
# Launch:
#   tmux new-session -d -s remaining "bash scripts/run_remaining_all.sh"
# Monitor:
#   tail -f logs/remaining_all.log
#   tmux attach -t remaining

set -e

PROJ="/home/yiliang/liang/AI_RL"
LOG="$PROJ/logs/remaining_all.log"
mkdir -p "$PROJ/logs"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate AI_RL
cd "$PROJ"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== Remaining experiments — $(date '+%Y-%m-%d') ==="
log "MultiGame Exp1(5 runs) + Exp3(9 runs) + MsPacman Exp2(9 runs) + Exp3(6 runs)"

# ── MultiGame Exp1: FL vs No-FL baseline (5 missing runs) ────────────
# Group A (no-FL): all 3 seeds missing
# Group B (FL-10k): seeds 123 and 777 missing (42 already done)
log ">>> [multigame/exp1] FL baseline — missing 5 runs"
for seed in 42 123 777; do
    log "--- multigame/exp1 group=A seed=$seed ---"
    python scripts/train_multigame.py \
        --experiment exp1_fl_baseline \
        --group A \
        --seed "$seed" \
        2>&1 | tee -a "$LOG"
    log "--- done ---"
done
for seed in 123 777; do
    log "--- multigame/exp1 group=B seed=$seed ---"
    python scripts/train_multigame.py \
        --experiment exp1_fl_baseline \
        --group B \
        --seed "$seed" \
        2>&1 | tee -a "$LOG"
    log "--- done ---"
done
log ">>> [multigame/exp1] complete"

# ── MultiGame Exp3: aggregation frequency ablation (9 runs) ──────────
log ">>> [multigame/exp3] agg freq ablation — 9 runs"
for group in A B C; do
    for seed in 42 123 777; do
        log "--- multigame/exp3 group=$group seed=$seed ---"
        python scripts/train_multigame.py \
            --experiment exp3_agg_freq \
            --group "$group" \
            --seed "$seed" \
            2>&1 | tee -a "$LOG"
        log "--- done ---"
    done
done
log ">>> [multigame/exp3] complete"

# ── MsPacman Exp2: frame stack ablation (9 runs) ──────────────────────
log ">>> [mspacman/exp2] frame stack — 9 runs"
for group in A B C; do
    for seed in 42 123 777; do
        log "--- mspacman/exp2 group=$group seed=$seed ---"
        python scripts/train_mspacman.py \
            --experiment exp2_frame_stack \
            --group "$group" \
            --seed "$seed" \
            2>&1 | tee -a "$LOG"
        log "--- done ---"
    done
done
log ">>> [mspacman/exp2] complete"

# ── MsPacman Exp3: DQN vs PPO (6 runs) ───────────────────────────────
log ">>> [mspacman/exp3] DQN vs PPO — 6 runs"
for group in A B; do
    for seed in 42 123 777; do
        log "--- mspacman/exp3 group=$group seed=$seed ---"
        python scripts/train_mspacman.py \
            --experiment exp3_algo_compare \
            --group "$group" \
            --seed "$seed" \
            2>&1 | tee -a "$LOG"
        log "--- done ---"
    done
done
log ">>> [mspacman/exp3] complete"

log "=== ALL remaining experiments complete ==="
