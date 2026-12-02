#!/bin/sh
# X3: sequential vs bounded (tau = 1, 2, 4) vs eventual, with and without a
# straggler (configs/x3/*.json: same seed and workload, only the mode and the
# straggler differ). Results: results/x3/<config>/run-<r>/.
# Usage: sh scripts/x3_consistency.sh [repeats]
set -eu
cd "$(dirname "$0")/.."
REPEATS="${1:-1}"
for cfg in configs/x3/*.json; do
  name="$(basename "$cfg" .json)"
  for r in $(seq 1 "$REPEATS"); do
    out="results/x3/$name/run-$r"
    ./bin/harness -config "$cfg" -out "$out" > /dev/null
    echo "$name run=$r -> $out/summary.json"
  done
done
