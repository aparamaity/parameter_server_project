package paramserver

import (
	"context"
	"testing"
	"time"
)

func worker(t *testing.T, lc *LocalCluster, id uint32) *Client {
	t.Helper()
	c, err := Connect(lc.ManagerAddr, id, ConnectOptions{Register: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func seq(it uint64) CallOptions {
	return CallOptions{Iteration: it, Consistency: Consistency{Mode: Sequential}}
}
func bounded(it uint64, tau uint32) CallOptions {
	return CallOptions{Iteration: it, Consistency: Consistency{Mode: Bounded, Tau: tau}}
}

// notDoneWithin asserts that a task is still running after d.
func notDoneWithin[T any](t *testing.T, task *Task[T], d time.Duration, what string) {
	t.Helper()
	time.Sleep(d)
	if task.Done() {
		_, err := task.Wait(context.Background())
		t.Fatalf("%s completed early (err %v)", what, err)
	}
}

func allEqual(t *testing.T, data []float64, want float64, what string) {
	t.Helper()
	for k, x := range data {
		if x != want {
			t.Fatalf("%s: key %d = %v, want %v", what, k, x, want)
		}
	}
}

// Sequential: iteration t's pushes are applied together, only once every
// active worker's push has arrived; a pull for t+1 then sees exactly w(t).
func TestSequentialBarrier(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	ctx := testContext(t)
	w1, w2, w3 := worker(t, lc, 1), worker(t, lc, 2), worker(t, lc, 3)
	observer := connect(t, lc, 99) // not registered: never awaited, never waits
	full := Target{Dense: true, Begin: 0, End: 1000}

	h1 := w1.Push(full, ones(1000), seq(1))
	h2 := w2.Push(full, ones(1000), seq(1))
	notDoneWithin(t, h2, 100*time.Millisecond, "push with one worker missing")
	early := w1.Pull(full, seq(2)) // must wait for iteration 1 to be applied
	v, err := observer.Pull(full).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	allEqual(t, v.Data, 0, "buffered pushes must not be visible yet")
	notDoneWithin(t, early, 50*time.Millisecond, "pull for iteration 2 before iteration 1 completed")

	h3 := w3.Push(full, ones(1000), seq(1))
	for i, h := range []*Task[Ack]{h1, h2, h3} {
		if _, err := h.Wait(ctx); err != nil {
			t.Fatalf("push %d: %v", i+1, err)
		}
	}
	got, err := early.Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	allEqual(t, got.Data, -3, "after the barrier") // all three gradients, applied once together
	if !got.HasProgress || got.Progress != 1 {
		t.Fatalf("progress %d (has %v), want 1", got.Progress, got.HasProgress)
	}
}

// A worker that leaves no longer holds back a barrier.
func TestLeaveUnblocksBarrier(t *testing.T) {
	lc := cluster(t, 2, 100, 1)
	ctx := testContext(t)
	w1, w2 := worker(t, lc, 1), worker(t, lc, 2)
	h := w1.Push(Target{Keys: []uint64{5}}, []float64{1}, seq(1))
	notDoneWithin(t, h, 100*time.Millisecond, "barrier waiting for worker 2")
	if err := w2.Leave(); err != nil {
		t.Fatal(err)
	}
	if _, err := h.Wait(ctx); err != nil {
		t.Fatalf("after worker 2 left: %v", err)
	}
}

// Bounded(tau): a pull for t waits until every worker completed t-tau-1. Worker B
// only touches server 0's keys; the empty "tick" it sends to server 1 is what lets
// server 1 see B's progress.
func TestBoundedDelayWaitsForSlowestWorker(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	ctx := testContext(t)
	a, b := worker(t, lc, 1), worker(t, lc, 2)
	full := Target{Dense: true, Begin: 0, End: 1000}
	for it := uint64(1); it <= 2; it++ {
		if _, err := a.Push(full, ones(1000), bounded(it, 1)).Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := a.Pull(full, bounded(2, 1)).Wait(ctx); err != nil { // needs iteration 0: no wait
		t.Fatal(err)
	}
	p := a.Pull(full, bounded(3, 1)) // needs everyone at iteration 1; B is at 0
	notDoneWithin(t, p, 100*time.Millisecond, "bounded pull ahead of the bound")

	m, _ := b.Map()
	key0 := m.Entries[0].Range.Begin // a key on server 0 only
	if _, err := b.Push(Target{Keys: []uint64{key0}}, []float64{1}, bounded(1, 1)).Wait(ctx); err != nil {
		t.Fatal(err)
	}
	v, err := p.Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if !v.HasProgress || v.Progress < 1 || 3-1-v.Progress > 1 {
		t.Fatalf("progress %d: server-side staleness %d exceeds tau = 1", v.Progress, 3-1-int(v.Progress))
	}
}

// Eventual: pulls never wait, whatever the other workers are doing.
func TestEventualNeverWaits(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	ctx := testContext(t)
	a := worker(t, lc, 1)
	_ = worker(t, lc, 2) // registered but idle
	start := time.Now()
	v, err := a.Pull(Target{Dense: true, Begin: 0, End: 1000},
		CallOptions{Iteration: 50, Consistency: Consistency{Mode: Eventual}}).Wait(ctx)
	if err != nil || time.Since(start) > time.Second {
		t.Fatalf("eventual pull: err %v after %v", err, time.Since(start))
	}
	if !v.HasProgress || v.Progress != 0 {
		t.Fatalf("progress %d (has %v), want 0: the reply reports how stale it is", v.Progress, v.HasProgress)
	}
}
