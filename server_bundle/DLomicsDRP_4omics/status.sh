#!/usr/bin/env bash
# Quick overview of running / finished experiments:   bash status.sh
cd "$(dirname "$0")"
echo "=== running processes ==="
ps -eo pid,etime,cmd | grep -E "run_scenarios.py|training.py|preprocess.py" | grep -v grep || echo "(none)"
echo
echo "=== GPU ==="
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv || echo "nvidia-smi not found"
echo
echo "=== run status ==="
for f in results/*/*/runs_status.csv; do [ -f "$f" ] && { echo "--- $f"; column -s, -t "$f"; }; done
echo
echo "=== latest epoch of unfinished runs ==="
for d in results/*/*/*/seed*; do
  [ -d "$d" ] || continue
  [ -f "$d/DONE" ] && continue
  [ -f "$d/history.csv" ] && echo "$d : epoch $(tail -n1 "$d/history.csv" | cut -d, -f1)  test_pearson $(tail -n1 "$d/history.csv" | cut -d, -f9)"
done
