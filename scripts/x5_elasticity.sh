#!/bin/sh
# X5: elasticity under load (configs/x5/*.json):
#   x5_static_eventual          baseline: 2 servers, no change
#   x5_static4_eventual         baseline: 4 servers, no change
#   x5_join_eventual            2 -> 4 servers at t = 2 s (add_server count 2)
#   x5_remove_eventual          4 -> 3 servers at t = 2 s (server 1 leaves gracefully)
#   x5_join_bounded2            bounded tau = 2 across a 2 -> 4 join (staleness must stay <= 2)
#   x5_join_sequential_oracle   sequential, dense: X1 oracle across two joins (2 -> 4)
#   x5_static_sequential_oracle the same without joins (oracle error baseline)
# The eventual and bounded runs use fixed gradients with a power-of-two learning
# rate, so summary.json's fixed_exact proves every push was applied exactly once.
# Results: results/x5/<config>/run-<r>/.
# Usage: sh scripts/x5_elasticity.sh [repeats]
set -eu
cd "$(dirname "$0")/.."
REPEATS="${1:-1}"
for cfg in configs/x5/*.json; do
  name="$(basename "$cfg" .json)"
  for r in $(seq 1 "$REPEATS"); do
    out="results/x5/$name/run-$r"
    ./bin/harness -config "$cfg" -out "$out" > /dev/null
    echo "$name run=$r -> $out/summary.json"
  done
done
