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
gofmt -w paramserver cmd
go test ./...
go test -race ./...
go vet ./...
```

These checks have not yet been executed: Go was unavailable in the authoring
session. Run them before treating this milestone as verified.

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

## Attribution

This initial scaffold was generated with OpenAI Codex. The provided course
materials conflict on whether GenAI coding is permitted; resolve that with the
teaching team before using this scaffold in a submission.
