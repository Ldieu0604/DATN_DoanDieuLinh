#!/usr/bin/env bash
# Launch scenarios in the background with nohup.
#
#   bash start.sh <missing> <scenarios|group> [gpu] [extra run_scenarios.py args...]
#
# Examples:
#   bash start.sh drop G1,G2 0
#   bash start.sh drop A 1                      # whole group A on GPU 1
#   bash start.sh drop C 0 --best gate          # leave-one-out with the best fusion
#   bash start.sh drop A2 0 --seeds 0,1,2       # extra seeds (group D)
#   bash start.sh zero G4 0                     # reproduce fg-graph.ipynb (985 cells)
set -euo pipefail
cd "$(dirname "$0")"

MISSING=${1:?missing: drop|zero}
WHAT=${2:?scenarios (e.g. G1,G2) or group (G|A|B|C|all)}
GPU=${3:-0}
shift $(( $# >= 3 ? 3 : $# ))

if [[ "$WHAT" =~ ^(G|A|B|C|E|F|M|all)$ ]]; then SEL=(--group "$WHAT"); else SEL=(--scenarios "$WHAT"); fi

mkdir -p logs
TAG="${MISSING}_${WHAT//,/-}_gpu${GPU}_$(date +%Y%m%d_%H%M%S)"
LOG="logs/${TAG}.out"
PY=${PYTHON:-python}

nohup "$PY" -u code/run_scenarios.py --missing "$MISSING" "${SEL[@]}" --gpu "$GPU" "$@" > "$LOG" 2>&1 &
PID=$!
echo "$PID $TAG" >> logs/pids.txt
echo "Started PID $PID"
echo "  master log : $LOG          (tail -f $LOG)"
echo "  run logs   : results/$MISSING/mix/<scenario>/seed<seed>/train.log"
echo "  stop       : kill $PID   (then kill the running code/training.py child if needed)"
