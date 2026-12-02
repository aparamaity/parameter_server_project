#!/bin/sh
# X2: the same workload (configs/x2_scaling.json, fixed seed) on 1, 2, 4 and 8 servers.
# Results go to results/x2_scaling/servers-<n>/. Usage: sh scripts/x2_scaling.sh [repeats]
set -eu
cd "$(dirname "$0")/.."
REPEATS="${1:-1}"
for n in 1 2 4 8; do
  for r in $(seq 1 "$REPEATS"); do
    out="results/x2_scaling/servers-$n/run-$r"
    ./bin/harness -config configs/x2_scaling.json -servers "$n" -out "$out" > /dev/null
    echo "servers=$n run=$r -> $out/summary.json"
  done
done
