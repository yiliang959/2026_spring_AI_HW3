#!/bin/bash
# Stage 2 ALL experiments: exp2 → exp1 → exp3
# 24 runs total, ~2.5h/run → est. ~60h on single GPU
#
# Launch:
#   tmux new-session -d -s stage2_all "bash scripts/run_stage2_all.sh"
# Monitor:
#   tail -f logs/stage2_all.log
#   tmux attach -t stage2_all

set -e

PROJ="/home/yiliang/liang/AI_RL"
LOG="$PROJ/logs/stage2_all.log"
mkdir -p "$PROJ/logs"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate AI_RL
cd "$PROJ"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== Stage 2 ALL experiments ==="
log "exp2 (9 runs) → exp1 (6 runs) → exp3 (9 runs) | ~60h total"

# ── exp2: encoder init comparison (priority — BC weights used here) ────
log ">>> [exp2] encoder init comparison start"
for group in A B C; do
    for seed in 42 123 777; do
        log "--- exp2 group=$group seed=$seed ---"
        python scripts/train_multigame.py \
            --experiment exp2_init_compare \
            --group "$group" \
            --seed "$seed" \
            2>&1 | tee -a "$LOG"
        log "--- exp2 group=$group seed=$seed done ---"
    done
done
log ">>> [exp2] all 9 runs complete"

# ── exp1: FL vs no-FL baseline ─────────────────────────────────────────
log ">>> [exp1] FL baseline start"
for group in A B; do
    for seed in 42 123 777; do
        log "--- exp1 group=$group seed=$seed ---"
        python scripts/train_multigame.py \
            --experiment exp1_fl_baseline \
            --group "$group" \
            --seed "$seed" \
            2>&1 | tee -a "$LOG"
        log "--- exp1 group=$group seed=$seed done ---"
    done
done
log ">>> [exp1] all 6 runs complete"

# ── exp3: aggregation frequency ablation ──────────────────────────────
log ">>> [exp3] aggregation freq ablation start"
for group in A B C; do
    for seed in 42 123 777; do
        log "--- exp3 group=$group seed=$seed ---"
        python scripts/train_multigame.py \
            --experiment exp3_agg_freq \
            --group "$group" \
            --seed "$seed" \
            2>&1 | tee -a "$LOG"
        log "--- exp3 group=$group seed=$seed done ---"
    done
done
log ">>> [exp3] all 9 runs complete"

log "=== ALL Stage 2 experiments complete ==="
