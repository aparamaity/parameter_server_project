# Distributed Systems coursework — first Go milestone

A single-node, in-memory parameter server and asynchronous client. Requires Go
1.22 or later. Uses only the standard library; no third-party dependencies.

## Run

From this directory, in terminal 1:

```sh
go run ./cmd/server
```

In terminal 2:

```sh
go run ./cmd/example
```

On a fresh server, key 42 changes from 0 to -0.2. Each further example run
subtracts another 0.2. The example assumes width 1 and learning rate 0.1.

## Check

```sh
gofmt -w paramserver cmd harness
go test ./...
go test -race ./...
go vet ./...
```

Verified with Go 1.27.4 on macOS (arm64): all four checks pass. Always run the
tests with `-race`; the concurrency test alone does not detect a missing lock.

## Test harness (Part B)

The harness emulates training workers (pull, simulated compute, push) through
the client API and writes the metrics of brief section 5.7. Experiments are
JSON files in `configs/` (JSON instead of YAML: the standard library has no
YAML parser). The same file and seed reproduce the same key sets, compute
times and gradients.

```sh
sh scripts/build.sh                                        # builds bin/server, bin/harness, bin/example
./bin/harness -config configs/x1_sequential_dense.json     # launches the server as its own process
./bin/harness -config configs/x1_sequential_dense.json -out /tmp/run1   # write results elsewhere
./bin/harness -config <file> -addr 127.0.0.1:9000          # use a server you started yourself
```

Output (in `output.dir`, default under `results/`, which git ignores):
`ops.csv`, `iterations.csv`, `convergence.csv`, `events.csv`, `summary.json`,
and `logs/server-0.log`.

Notes on the metrics:

- `bytes_out`/`bytes_in` in `ops.csv` are the application payload (8 bytes per
  key id and per value). Exact wire bytes, including gob and RPC framing, are
  totalled per run in `summary.json` (`wire_bytes_sent`, `wire_bytes_received`).
- `staleness` = (t − 1) minus the iteration that every worker has fully
  completed when the pull returns.
- Until Part C only `cluster.servers: 1` is supported.

## API and semantics

- `Dial(address)` connects to a server; `Close()` closes the connection.
- `Pull(Target)` returns `*Task[Values]`.
- `Push(Target, gradients)` returns `*Task[Ack]`.
- `task.Wait(context)` waits; context expiration does not cancel the task.
- `task.Done()` checks completion without blocking.
- Sparse targets use `Target{Keys: []uint64{10, 20}}`.
- Dense targets use `Target{Dense: true, Begin: 10, End: 13}` (end excluded).
- Values are flat, key-major float64 vectors. Width is configured on the server.
- Missing values are zero. Duplicate keys are rejected. Empty requests are valid.
- The update is `w -= learningRate * gradient`; pushes are serialized with a lock.
- Inputs are copied at submission. Returned task results must be treated read-only.
- A push acknowledgement means applied in memory, not replicated or persisted.
- Requests use Go net/rpc over TCP. No automatic retries: retrying a push manually
  can apply it twice. There is no ordering guarantee between concurrent calls;
  explicitly wait for a push before a dependent pull in this milestone.
- The target size is limited to one million keys per request. This is a local
  trusted-process prototype, not a hardened public network service.

## Status and next work

Implemented: default SGD update, configurable learning rate and vector width,
key lists/ranges, RPC client/server, asynchronous handles, concurrency protection,
and initial tests.

Not implemented: custom update-rule registration, task dependencies, stable task
IDs and deduplication, full typed coursework errors, distribution, vector clocks,
consistency policies, replication, elasticity, or the Part B harness.

Next milestone: task dependencies and failure propagation; operation IDs and
idempotence; configurable update-rule registration. Agree these interfaces with
the group before distribution work.


