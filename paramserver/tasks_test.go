package paramserver

import (
	"context"
	"errors"
	"net/rpc"
	"testing"
	"time"
)

// pending returns a task that completes only when finish is called.
func pending() (*Task[Ack], func(err error)) {
	t := &Task[Ack]{done: make(chan struct{})}
	return t, func(err error) { t.err = err; close(t.done) }
}

func pullOne(t *testing.T, c *Client, key uint64) float64 {
	t.Helper()
	v, err := c.Pull(Target{Keys: []uint64{key}}).Wait(testContext(t))
	if err != nil {
		t.Fatal(err)
	}
	return v.Data[0]
}

// A3: a task with an unfinished dependency must not reach the server.
func TestDependencyHoldsBackTask(t *testing.T) {
	c, ctx := testClient(t, 1), testContext(t)
	blocker, finish := pending()
	h := c.Push(Target{Keys: []uint64{5}}, []float64{3}, CallOptions{Deps: []Waiter{blocker}})
	time.Sleep(50 * time.Millisecond)
	if h.Done() || pullOne(t, c, 5) != 0 {
		t.Fatal("push ran before its dependency completed")
	}
	finish(nil)
	if _, err := h.Wait(ctx); err != nil {
		t.Fatal(err)
	}
	if got := pullOne(t, c, 5); got != -3 {
		t.Fatalf("after the dependency completed: got %v, want -3", got)
	}
}

// Brief 5.2: a task whose dependency failed fails with DEPENDENCY_FAILED and must not execute;
// the failure propagates down a chain of dependencies.
func TestFailedDependencyPreventsExecution(t *testing.T) {
	c, ctx := testClient(t, 1), testContext(t)
	blocker, finish := pending()
	h1 := c.Push(Target{Keys: []uint64{9}}, []float64{1}, CallOptions{Deps: []Waiter{blocker}})
	h2 := c.Push(Target{Keys: []uint64{9}}, []float64{1}, CallOptions{Deps: []Waiter{h1}})
	finish(errorf(CodeUnavailable, "simulated failure"))
	for i, h := range []*Task[Ack]{h1, h2} {
		if _, err := h.Wait(ctx); CodeOf(err) != CodeDependencyFailed {
			t.Fatalf("task %d: got %v, want DEPENDENCY_FAILED", i+1, err)
		}
	}
	if got := pullOne(t, c, 9); got != 0 {
		t.Fatalf("a task with a failed dependency executed: key 9 = %v", got)
	}
}

// Without a dependency a pull can overtake the push issued just before it
// (each call runs in its own goroutine). With deps=[push] it never does.
func TestPullDependingOnPushSeesIt(t *testing.T) {
	c, ctx := testClient(t, 1), testContext(t)
	for i := 1; i <= 200; i++ {
		h := c.Push(Target{Keys: []uint64{1}}, []float64{1})
		v, err := c.Pull(Target{Keys: []uint64{1}}, CallOptions{Deps: []Waiter{h}}).Wait(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if v.Data[0] != float64(-i) {
			t.Fatalf("iteration %d: pull saw %v, want %v", i, v.Data[0], -i)
		}
	}
}

// A retried push (same TaskID) is acknowledged but applied only once, even out of order.
func TestDuplicateTaskAppliedOnce(t *testing.T) {
	c := testClient(t, 1)
	call := func(seq uint64) Ack {
		var ack Ack
		req := PushRequest{Target: Target{Keys: []uint64{2}}, Values: []float64{1}, Task: TaskID{Worker: 7, Seq: seq}}
		if err := c.rpc.Call("ParameterServer.Push", req, &ack); err != nil {
			t.Fatal(err)
		}
		return ack
	}
	for _, step := range []struct {
		seq uint64
		dup bool
	}{{3, false}, {1, false}, {3, true}, {2, false}, {1, true}, {2, true}} {
		if ack := call(step.seq); ack.Duplicate != step.dup {
			t.Fatalf("seq %d: duplicate=%v, want %v", step.seq, ack.Duplicate, step.dup)
		}
	}
	if got := pullOne(t, c, 2); got != -3 {
		t.Fatalf("3 distinct tasks should give -3, got %v", got)
	}
}

func TestErrorCodesAreDistinguishable(t *testing.T) {
	c, ctx := testClient(t, 1), testContext(t)
	_, err := c.Push(Target{Keys: []uint64{1, 2}}, []float64{1}).Wait(ctx)
	var pe *Error
	if !errors.As(err, &pe) || pe.Code != CodeInvalidArgument {
		t.Fatalf("length mismatch: got %#v, want *Error INVALID_ARGUMENT", err)
	}
	if CodeOf(classify(rpc.ServerError("NOT_OWNER: key 7 moved"))) != CodeNotOwner {
		t.Fatal("NOT_OWNER prefix not recognised")
	}
	never, _ := pending()
	if _, err := never.WaitTimeout(10 * time.Millisecond); CodeOf(err) != CodeTimeout {
		t.Fatalf("WaitTimeout: got %v, want TIMEOUT", err)
	}
	c.Close()
	if _, err := c.Pull(Target{Keys: []uint64{1}}).Wait(context.Background()); CodeOf(err) != CodeUnavailable {
		t.Fatalf("closed client: got %v, want UNAVAILABLE", err)
	}
	if CodeOf(nil) != "" {
		t.Fatal("CodeOf(nil) should be empty")
	}
}

func TestSetUpdaterChangesRule(t *testing.T) {
	c, ctx := testClient(t, 1), testContext(t)
	if _, err := c.SetUpdater(UpdateRule{Name: "sgd_l2", LearningRate: 0.5, Lambda: 1}).Wait(ctx); err != nil {
		t.Fatal(err)
	}
	c.Push(Target{Keys: []uint64{4}}, []float64{2}).Wait(ctx) // 0 - 0.5*(2 + 1*0)  = -1
	c.Push(Target{Keys: []uint64{4}}, []float64{0}).Wait(ctx) // -1 - 0.5*(0 + 1*-1) = -0.5
	if got := pullOne(t, c, 4); got != -0.5 {
		t.Fatalf("sgd_l2: got %v, want -0.5", got)
	}
	for _, bad := range []UpdateRule{{Name: "adam", LearningRate: 1}, {Name: "sgd", LearningRate: -1}, {Name: "sgd_l2", LearningRate: 1, Lambda: -2}} {
		if _, err := c.SetUpdater(bad).Wait(ctx); CodeOf(err) != CodeInvalidArgument {
			t.Fatalf("%+v: got %v, want INVALID_ARGUMENT", bad, err)
		}
	}
}

func TestSeqSet(t *testing.T) {
	var s seqSet
	for _, n := range []uint64{2, 4, 1} {
		s.add(n)
	}
	if !s.has(1) || !s.has(2) || s.has(3) || !s.has(4) || s.low != 2 || len(s.above) != 1 {
		t.Fatalf("seqSet = %+v", s)
	}
	s.add(3)
	if s.low != 4 || len(s.above) != 0 {
		t.Fatalf("contiguous prefix not compacted: %+v", s)
	}
}
