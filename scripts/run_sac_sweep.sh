#!/usr/bin/env bash
# Launch SAC with and without domain randomization over 5 seeds, in parallel.
# Each run uses 1 CPU thread; logs go to results/sac/logs/.
#
#   bash scripts/run_sac_sweep.sh                 # 300k steps, seeds 0-4
#   STEPS=500000 SEEDS="0 1 2" bash scripts/run_sac_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=${STEPS:-300000}
SEEDS=${SEEDS:-"0 1 2 3 4"}
EXTRA=${EXTRA:-}
mkdir -p results/sac/logs

pids=()
for seed in $SEEDS; do
  uv run python scripts/train_sac.py --seed "$seed" --total-steps "$STEPS" $EXTRA \
    > "results/sac/logs/furuta_s${seed}.log" 2>&1 &
  pids+=($!)
  uv run python scripts/train_sac.py --seed "$seed" --total-steps "$STEPS" --dr $EXTRA \
    > "results/sac/logs/furuta_dr_s${seed}.log" 2>&1 &
  pids+=($!)
done

echo "launched ${#pids[@]} runs: ${pids[*]}"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
echo "all runs finished (failures: $fail)"
exit $fail
