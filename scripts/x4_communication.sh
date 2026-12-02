#!/bin/sh
# X4: communication optimisations against the baseline (configs/x4/*.json):
#   x4_sparse_*, x4_dense_*   eventual consistency; bytes and latency per variant
#   x4_convergence_*          sequential, dense full range; accuracy cost (f32, filters)
# Within each family only the "optimizations" section differs (same seed and
# workload). Results: results/x4/<config>/run-<r>/.
# Usage: sh scripts/x4_communication.sh [repeats]
set -eu
cd "$(dirname "$0")/.."
REPEATS="${1:-1}"
for cfg in configs/x4/*.json; do
  name="$(basename "$cfg" .json)"
  for r in $(seq 1 "$REPEATS"); do
    out="results/x4/$name/run-$r"
    ./bin/harness -config "$cfg" -out "$out" > /dev/null
    echo "$name run=$r -> $out/summary.json"
  done
done
