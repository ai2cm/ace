#!/bin/bash
# wait for the three prescribed-stress forecasts, fetch their monthly outputs, score
export PATH=/home/troya/miniconda3/envs/fme/bin:$PATH
cd /home/troya/glo12-1deg/fc2026
declare -A EX=([2026-05-03]=01M9EHRVND6JXMRSZQM4HN572M [2026-06-02]=01M9EHRZ8HHY1HX25DJ9YKC2HT [2026-07-02]=01M9EHS2G5G3H8HR8D7YRW8NK2)
for i in $(seq 1 240); do
  left=0
  for D in "${!EX[@]}"; do
    [ -f results_stress/$D/atmosphere/monthly_mean_predictions.nc ] && [ -f results_stress/$D/ocean/monthly_mean_predictions.nc ] && continue
    J=$(beaker experiment get ${EX[$D]} --format json | jq -r '.[0].jobs[-1] | "\(.status.exitCode // "none") \(.result.beaker)"'); set -- $J
    if [ "$1" = none ]; then left=$((left+1)); continue; fi
    if [ "$1" != 0 ]; then echo "$D FAILED exit $1 (${EX[$D]})"; exit 1; fi
    mkdir -p results_stress/$D
    beaker dataset fetch $2 --prefix ocean/monthly_mean_predictions.nc -o results_stress/$D > /dev/null 2>&1
    beaker dataset fetch $2 --prefix atmosphere/monthly_mean_predictions.nc -o results_stress/$D > /dev/null 2>&1
    [ -f results_stress/$D/atmosphere/monthly_mean_predictions.nc ] && echo "$(date -u +%T) $D fetched" || left=$((left+1))
  done
  [ $left = 0 ] && break
  sleep 120
done
[ $left = 0 ] || { echo "timed out with $left unfinished"; exit 1; }
python diag/score_stress.py 2>&1 | grep -v -i "warn\|upgrade"
