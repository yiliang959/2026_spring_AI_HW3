#!/bin/bash
# Experiment 4: FedPPO + IMPALA CNN — FedAvg (A) vs FedProx (B)
# 2 groups × 3 seeds = 6 runs, 5M steps each, ~8.5h/run → ~51h total
#
# Launch:
#   tmux new-session -d -s exp4 "bash scripts/run_exp4_fedppo.sh"
# Monitor:
#   tail -f logs/exp4_fedppo.log
#   tmux attach -t exp4

set -e

PROJ="/home/yiliang/liang/AI_RL"
LOG="$PROJ/logs/exp4_fedppo.log"
mkdir -p "$PROJ/logs"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate AI_RL
cd "$PROJ"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== Experiment 4: FedPPO + IMPALA CNN (5M steps) ==="
log "Group A: FedAvg (mu=0)  |  Group B: FedProx (mu=0.1)"
log "Seeds: 42 123 777  |  Est. ~51h total"

for group in A B; do
    for seed in 42 123 777; do
        log "--- exp4 group=$group seed=$seed ---"
        python scripts/train_multigame.py \
            --experiment exp4_fedppo \
            --group "$group" \
            --seed "$seed" \
            2>&1 | tee -a "$LOG"
        log "--- exp4 group=$group seed=$seed done ---"
    done
done

log "=== Experiment 4 complete ==="
