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

Configs in `configs/`:

| Config | Purpose |
|---|---|
| `x1_single_worker.json` | X1 oracle check with one worker (must match the formula) |
| `x1_sequential_dense.json` | X1 with four workers (shows the gap without a global barrier) |
| `b_sparse_zipf_1m.json` | The brief's example workload: 10^6 keys, Zipf, stragglers, tau = 2 |
| `b_scenario_workers.json` | Scenario engine: link delay, kill a worker, add workers |
| `b_kill_server.json` | Kills the only server mid-run (no recovery until Part F) |

Output (in `output.dir`, default under `results/`, which git ignores):

| File | Contents |
|---|---|
| `ops.csv` | one row per push/pull: `ts_ns, worker, iteration, op, n_keys, bytes_out, bytes_in, latency_ms, status, retries` |
| `iterations.csv` | `worker, iteration, t_start, t_end, staleness` |
| `convergence.csv` | observer samples of ‖w − w*‖ plus a final sample |
| `oracle.csv` | dense full-range `target_diff` runs only: worker 0's measured distance per iteration vs the brief's formula |
| `throughput.csv` | θ(t): completed pushes in a 1 s sliding window, every 100 ms |
| `events.csv` | every scenario event and its outcome |
| `summary.json` | throughput, p50/p99 latencies, bytes, distances, staleness, recovery times, worker errors, `retried_ops`; with `gradient: fixed`, `fixed_exact` / `fixed_max_abs_diff` (exactly-once check, below) |
| `logs/server-0.log` | the server process's log |

Scenario actions (brief section 5.6), triggered by `time_s` or by the iteration
of the slowest active worker:

| Action | Status |
|---|---|
| `kill_server` (`target`) | SIGKILL of the server process. With one server there is no recovery (Part F). |
| `kill_worker` (`target`) | Cancels the worker and closes its connection. |
| `add_worker` (`args.count`) | New workers join at the current iteration. |
| `delay_link` (`args.ms`, `args.jitter_ms`, optional `args.worker`) | A TCP proxy delays each direction of the worker-to-server link. |
| `add_server` (`args.count`, default 1) | Starts new server processes; each joins the running cluster (Part E). Runs in the background; the outcome records how long the joins took. |
| `remove_server` (`target` = server id) | Graceful removal through the manager, then the process is stopped (Part E). |
| `drop_link`, `partition` | Recorded as unsupported (need Part F). |

Notes on the metrics:

- `bytes_out`/`bytes_in` in `ops.csv` are the application payload (8 bytes per
  key id and per value). Exact wire bytes, including gob and RPC framing, are
  totalled per run in `summary.json` (`wire_bytes_sent`, `wire_bytes_received`).
  gob encodes integers in variable length, so wire bytes can be lower.
- `staleness` = (t − 1) minus the iteration that every active worker has fully
  completed when the pull returns.
- Recovery time: θ_pre is the median θ over the 5 s before the event. Because θ
  uses a 1 s window it stays high just after any event, so we measure from the
  first dip below 0.9·θ_pre to the first sample back at or above it. No dip
  gives 0. `null` means throughput never came back before the run ended.
- The harness always runs a manager plus `cluster.servers` servers;
  `-servers N` overrides the config (used by `scripts/x2_scaling.sh`).
- `retries` in `ops.csv`: how deep the request had to retry after a stale map
  or an unreachable server (0 = first attempt succeeded).
- Exactly-once check: with `gradient: fixed` the gradient depends only on
  (worker, iteration, key), so the harness replays every worker's key stream
  offline and compares the final model (`fixed_exact`). With a power-of-two
  learning rate the comparison is bitwise. It is skipped with `f32`, the
  threshold filter, worker churn or a killed server.

## Distributed cluster (Part C)

A manager owns the ownership map; servers register with it and serve only the
key ranges it assigns; routed clients cache the map and talk to servers directly.

```sh
sh scripts/build.sh
./bin/manager -addr 127.0.0.1:8999 -servers 2 -keys 1000000 -width 1 -rate 0.1   # terminal 1
./bin/server  -addr 127.0.0.1:9001 -manager 127.0.0.1:8999                       # terminal 2
./bin/server  -addr 127.0.0.1:9002 -manager 127.0.0.1:8999                       # terminal 3
./bin/harness -config configs/x1_single_worker.json -addr 127.0.0.1:8999          # use that cluster
sh scripts/x2_scaling.sh 3      # X2: the same workload on 1, 2, 4, 8 servers, 3 runs each
```

- Partitioning: range partitioning with the table held by the manager. The key
  space `[0, keys)` is split into equal contiguous ranges, one per server; the
  last range extends to the maximum key, so every key has exactly one owner.
- Start-up: the manager waits for `-servers` registrations, tells each server its
  range, and only then publishes map version 1.
- `paramserver.Connect(managerAddr, workerID)` returns a routed client with the
  same Push/Pull/Wait API. A request is split by owner (a dense range becomes
  one sub-range per overlapping server; sparse keys are grouped by server), the
  parts are sent in parallel, and the replies are merged back into the caller's
  key order.
- A server checks ownership under the same lock as the update, so a request
  rejected with `NOT_OWNER` changed nothing. The client then refreshes its map
  from the manager and re-routes only the rejected part (up to 12 rounds).
  `INVALID_ARGUMENT` is never retried.
- Each sub-request carries its own task id; an unchanged sub-request resent to
  the same server keeps its id, so a duplicate is suppressed.
- A server started without `-manager` owns every key (standalone, as in Part A),
  so `go run ./cmd/server` + `go run ./cmd/example` still work as before.

### Per-range vector clocks (Part C3)

- Each server keeps one vector clock per key range: for every worker, the latest
  iteration of that worker's pushes applied to the range. A push with
  `CallOptions{Iteration: t}` splits clock ranges only at its own boundaries;
  neighbouring ranges whose clocks become equal are merged again.
- Push acknowledgements and pull replies carry `Clock`: the component-wise
  maximum over the touched keys (the freshest update from each worker).
- `client.Stats()` (via `Manager.Stats`) reports the number of logical clocks per
  server. The harness samples it into `clocks.csv` and writes the final count to
  `summary.json` (`clock_count`, `clocks_per_server`).
- The last server owns keys up to the top of the key space, so once the model's
  keys are touched its untouched tail is one extra (zero) clock.

```sh
./bin/harness -config configs/c3_clocks_dense_full.json     # range-heavy: count stays at 1 per server
./bin/harness -config configs/c3_clocks_dense_random.json   # random ranges: grows slowly
./bin/harness -config configs/c3_clocks_sparse.json         # random single keys: grows towards one per key
```

### Consistency models (Part C4)

Set per call with `CallOptions{Iteration: t, Consistency: paramserver.Consistency{Mode: ..., Tau: ...}}`
(the harness takes `consistency.mode` and `consistency.tau` from the config). Workers
connect with `ConnectOptions{Register: true}` so that servers know whom to wait for;
`client.Leave()` deregisters.

| Mode | What the servers do | Guarantee |
|---|---|---|
| `Sequential` (tau = 0) | Buffer iteration t's pushes; apply their sum once every active worker's push for t has arrived; a pull for t waits until t-1 is applied | Every pull for t sees exactly w(t-1): the X1 oracle holds for any number of workers |
| `Bounded` (tau) | Apply pushes on arrival; a pull for t waits until every active worker has completed t-tau-1 | Server-reported staleness <= tau |
| `Eventual` | Apply on arrival; never wait | Every push is eventually applied; no staleness bound |

- Each server keeps a progress clock (per worker: the last iteration fully applied
  there). A push for iteration t also sends an empty "tick" to servers it does not
  touch, in sequential and bounded modes, so every server sees every worker's progress.
- Pull replies carry `Progress` (the least-advanced worker's iteration on the
  servers that answered); the harness reports staleness as (t-1) - Progress.
- Membership: workers register with the manager, which tells every server.
  A killed worker is deregistered by the harness at once (a stand-in for failure
  detection, which is Part F4), so barriers and bounded pulls do not block forever.
- Waiting pulls and buffered pushes give up after 2 minutes with `TIMEOUT`.

```sh
sh scripts/x3_consistency.sh 3   # X3: sequential, bounded tau=1,2,4, eventual; with and without a straggler (configs/x3/)
```

## Elasticity (Part E)

Servers can join and leave while workers keep training.

```sh
./bin/server -addr 127.0.0.1:9003 -manager 127.0.0.1:8999   # joins a running cluster
./bin/psctl map                 # ownership map (psctl -manager <addr> ... for another manager)
./bin/psctl stats               # per-server ranges, keys, clocks
./bin/psctl remove 1            # graceful removal of server 1
sh scripts/x5_elasticity.sh 3   # X5: joins and removal under load, 3 runs per config
```

- Join: a server that registers after start-up gets the upper half of the
  range holding the most model keys. It copies the range from the owner in two
  phases (`ParameterServer.Fetch`): a snapshot while the owner keeps serving,
  then the keys that changed during the copy; at that moment the owner stops
  owning the range and later requests get `NOT_OWNER`. Only then does the
  manager publish the new map. Clients refresh and re-route as in Part C.
- Graceful removal (`Manager.RemoveServer`): each of the server's ranges is
  fetched by a neighbouring server the same way, then the map is published
  without it.
- One change at a time; no acknowledged push is lost (tested under load).
- Consistency across a join (sequential and bounded modes): the transfer also
  hands over the progress clock and pending barrier work for the range, and the
  old owner adopts the new map version at once. Clients learn from replies that
  their map is stale and refresh it. Each client then sends a catch-up tick
  ("I have finished every iteration up to t") to a server for the iterations
  before its pushes started including that server, where t only counts pushes
  that have all completed. A server that a re-routed part left behind gets a
  tick too. Sequential pushes check ownership and join the barrier atomically,
  so a transfer cannot strand their gradients. The X1 oracle stays exact across
  joins mid-run (stress-tested: 50 repeated runs under load).
- Known limitation: graceful removal is exactly-once in every mode, but in
  sequential and bounded modes a barrier at the receiving neighbour can complete
  before a stale worker's re-routed part arrives (it then applies late). Fixing
  it needs the client's map version in each request so the neighbour counts
  only complete arrivals.
- Clients retry each rejected part on its own, as soon as it is rejected. An
  earlier version retried a request's rejected parts only after all its parts
  had returned; with two joins and two workers on different stale maps that
  deadlocked in sequential mode (each worker held a barrier the other needed).
  `TestStaleMapsAfterTwoJoinsDoNotDeadlock` reproduces it.
- X5 (`configs/x5/`): doubling 2 → 4 servers and removing one under load, in
  eventual, bounded and sequential modes; every run checks exactly-once
  (`fixed_exact`) or the X1 oracle.
- Not moved with a range: task-id records (a retried push whose first reply
  was lost during a move could apply twice: a fault-tolerance case, Part F)
  and key caches (a miss resends the keys).

## Communication optimisations (Part D)

All are off by default (the baseline). Enable them per experiment with an
`optimizations` section in the config, or per client with `ConnectOptions`:

```json
"optimizations": { "key_cache": true, "precision": "f32", "filter_threshold": 0.001 }
```

- Key caching (`key_cache`, `ConnectOptions{KeyCache: true}`): a pull sends each
  sparse part's keys with a 64-bit signature and asks the server not to echo
  them back; the following push sends only the signature and key count. The
  server keeps up to 64 key lists per worker. On a miss it returns
  `KEY_CACHE_MISS` without applying anything, and the client resends the same
  task with the full list. `summary.json` reports `key_cache_hits` and
  `key_cache_misses`. Signatures are 64-bit FNV-1a hashes: a collision would go
  undetected, with probability about n^2 / 2^64 for n cached lists.
- Precision (`precision`, `ConnectOptions{Precision: ...}`): how pushed gradients
  and pulled values travel. Servers always store and update in float64.
  - `f64` (default): gob `[]float64`. gob writes each float as a
    variable-length number, so 0.0 costs 1 byte and random values up to 9.
  - `f64packed`: raw 8-byte floats; bit-exact. Separates gob's encoding cost
    from precision. It can be *larger* than `f64` when many values are 0.
  - `f32`: raw 4-byte floats; each value is rounded (relative error <= 2^-24),
    so the X1 oracle no longer matches to 1e-12 (about 3e-8 in our test).
    Values outside float32's range become infinite and are rejected.
- Threshold filter (`filter_threshold`, `ConnectOptions{FilterThreshold: x}`): a
  key whose gradient entries all have |g| < x is not pushed; this equals pushing
  a zero gradient for it. Sparse parts send only the kept keys (with key caching:
  the cached list's signature plus a 1-bit-per-key keep-mask); a dense range
  becomes a sparse list when that is smaller, otherwise dropped entries are sent
  as 0. A part with nothing left is still sent empty, so sequential barriers and
  bounded progress keep working. Cost: updates below the threshold are lost, so
  training stalls near it. `summary.json` reports `filtered_keys` and
  `filtered_fraction`.

```sh
sh scripts/x4_communication.sh 3   # X4: baseline vs each optimisation vs all three (sparse, dense), plus accuracy runs
```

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
- The update rule defaults to SGD, `w -= learningRate * gradient`; pushes are
  serialized with a lock. `client.SetUpdater(paramserver.UpdateRule{Name: "sgd_l2",
  LearningRate: 0.1, Lambda: 0.01})` switches to SGD with an L2 term. Rules are
  chosen by name; the server never runs client code.
- Inputs are copied at submission. Returned task results must be treated read-only.
- A push acknowledgement means applied in memory, not replicated or persisted.
- Requests use Go net/rpc over TCP. Calls in flight have no ordering guarantee
  between them; express order with dependencies:
  `c.Pull(t, paramserver.CallOptions{Deps: []paramserver.Waiter{pushTask}})` is
  not sent until `pushTask` completes. If a dependency failed, the task fails with
  `DEPENDENCY_FAILED` and is never sent.
- Every push carries a task id (worker id, sequence number). The server applies
  each task id at most once and acknowledges a repeat with `Ack{Duplicate: true}`,
  so retrying a push is safe. `Dial` picks a random worker id; use
  `DialWorker(addr, id)` to choose one, and never share an id between clients.
- Errors are `*paramserver.Error` with a `Code`: `INVALID_ARGUMENT` (do not retry),
  `NOT_OWNER`, `UNAVAILABLE`, `TIMEOUT`, `DEPENDENCY_FAILED`. `paramserver.CodeOf(err)`
  classifies any error, including context errors (`TIMEOUT`). `task.WaitTimeout(d)`
  returns a `TIMEOUT` error when `d` passes; the task keeps running.
- The target size is limited to one million keys per request. This is a local
  trusted-process prototype, not a hardened public network service.

## Status and next work

Implemented: default SGD update, configurable learning rate and vector width,
key lists/ranges, RPC client/server, asynchronous handles, concurrency protection,
update-rule registration, task dependencies with failure propagation, task ids
with duplicate suppression, typed errors, the Part B harness, distribution
(manager, range partitioning, client routing with map refresh), per-range
vector clocks, sequential / bounded-delay / eventual consistency,
communication optimisations (Part D: key caching, reduced precision, threshold
filter) and elasticity (Part E: server join and graceful removal under load,
consistency across changes, X5).

Not implemented yet: replication and fault tolerance (Part F).


