package paramserver

import (
	"context"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
	"time"
)

// emulate runs `workers` training loops against lc (pull -> g = W - w* -> push),
// like the harness: worker k touches the dense range ranges[k] every iteration,
// waits for its own push t-tau-1 before pulling t (tau = 0 for sequential), and
// all workers register before any starts. event(it) runs (in the background)
// when worker 0 reaches that iteration. It returns, for every iteration t,
// ||w(t-1) - w*|| over all keys as seen by worker 0's pull... restricted to
// worker 0's range, and the maximum server-reported staleness.
type emuResult struct {
	dist         []float64 // dist[t] = distance of worker 0's pulled weights (its own range)
	maxStaleness int
}

func emulate(t *testing.T, lc *LocalCluster, target []float64, ranges []Range, iters int, cons Consistency,
	event func(it int)) emuResult {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	tau := 0
	if cons.Mode == Bounded {
		tau = int(cons.Tau)
	}
	var clients []*Client
	for k := range ranges { // phase 1: everyone registers
		c, err := Connect(lc.ManagerAddr, uint32(k+1), ConnectOptions{Register: true})
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		clients = append(clients, c)
	}
	res := emuResult{dist: make([]float64, iters+1)}
	var mu sync.Mutex
	var wg sync.WaitGroup
	var events sync.WaitGroup
	for k, c := range clients { // phase 2: everyone starts
		wg.Add(1)
		go func() {
			defer wg.Done()
			rg := ranges[k]
			tg := Target{Dense: true, Begin: rg.Begin, End: rg.End}
			pushes := make([]*Task[Ack], iters+1)
			for it := 1; it <= iters; it++ {
				if k == 0 && event != nil {
					events.Add(1)
					go func(it int) { defer events.Done(); event(it) }(it)
				}
				if j := it - tau - 1; j >= 1 {
					if _, err := pushes[j].Wait(ctx); err != nil {
						t.Errorf("worker %d push %d: %v", k, j, err)
						return
					}
				}
				opts := CallOptions{Iteration: uint64(it), Consistency: cons}
				v, err := c.Pull(tg, opts).Wait(ctx)
				if err != nil {
					t.Errorf("worker %d pull %d: %v", k, it, err)
					return
				}
				g := make([]float64, len(v.Data))
				sum := 0.0
				for i, x := range v.Data {
					d := x - target[rg.Begin+uint64(i)]
					g[i], sum = d, sum+d*d
				}
				mu.Lock()
				if v.HasProgress {
					res.maxStaleness = max(res.maxStaleness, it-1-int(v.Progress))
				}
				if k == 0 {
					res.dist[it] = math.Sqrt(sum)
				}
				mu.Unlock()
				pushes[it] = c.Push(tg, g, opts)
			}
			if _, err := pushes[iters].Wait(ctx); err != nil {
				t.Errorf("worker %d last push: %v", k, err)
			}
		}()
	}
	wg.Wait()
	events.Wait()
	return res
}

func targetVector(n int) []float64 {
	r := rand.New(rand.NewPCG(21, 22))
	w := make([]float64, n)
	for i := range w {
		w[i] = r.NormFloat64()
	}
	return w
}

func norm2(xs []float64) float64 {
	s := 0.0
	for _, x := range xs {
		s += x * x
	}
	return math.Sqrt(s)
}

// checkOracle: in sequential mode the distance seen at iteration t must be
// factor^(t-1) * initial, to numerical precision, across any server changes.
func checkOracle(t *testing.T, res emuResult, initial, factor float64, iters int) {
	t.Helper()
	for it := 1; it <= iters; it++ {
		want := math.Pow(factor, float64(it-1)) * initial
		if rel := math.Abs(res.dist[it]-want) / want; rel > 1e-9 {
			t.Fatalf("iteration %d: distance %.15g, formula %.15g (relative error %.2g)", it, res.dist[it], want, rel)
		}
	}
	if res.maxStaleness != 0 {
		t.Fatalf("sequential mode: staleness %d", res.maxStaleness)
	}
}

func seqCluster(t *testing.T, servers int, numKeys uint64, lr float64) *LocalCluster {
	t.Helper()
	lc, err := StartLocalCluster(servers, numKeys, 1, SGD(lr))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lc.Close)
	return lc
}

// X1 across two joins (2 -> 4 servers) mid-run: every worker pushes the whole
// key space, so the oracle holds only if barrier work in flight moves intact.
func TestSequentialOracleAcrossJoins(t *testing.T) {
	const n, workers, iters, lr = 2000, 4, 30, 0.05
	lc := seqCluster(t, 2, n, lr)
	target := targetVector(n)
	full := make([]Range, workers)
	for k := range full {
		full[k] = Range{0, n}
	}
	res := emulate(t, lc, target, full, iters, Consistency{Mode: Sequential}, func(it int) {
		if it == 8 || it == 18 {
			if _, err := lc.AddServer(); err != nil {
				t.Error(err)
			}
		}
	})
	checkOracle(t, res, norm2(target), 1-lr*workers, iters) // factor 0.8
	if m := checkMap(t, lc, 4); m.Version != 3 {
		t.Fatalf("map version %d, want 3", m.Version)
	}
}

// Catch-up: each worker trains its own block of keys, so after the join only
// worker 1 touches the moved range [500, 1000). The new server learns that
// workers 0, 2 and 3 finished an iteration only from ticks and catch-up ticks.
func TestJoinCatchUpSequentialAndBounded(t *testing.T) {
	const n, iters, lr = 2000, 30, 0.1
	blocks := []Range{{0, 500}, {500, 1000}, {1000, 1500}, {1500, 2000}}
	for _, cons := range []Consistency{{Mode: Sequential}, {Mode: Bounded, Tau: 1}} {
		lc := seqCluster(t, 2, n, lr) // ranges [0, 1000) and [1000, max): the join takes [500, 1000)
		target := targetVector(n)
		res := emulate(t, lc, target, blocks, iters, cons, func(it int) {
			if it == 10 {
				if _, err := lc.AddServer(); err != nil {
					t.Error(err)
				}
			}
		})
		m := checkMap(t, lc, 3)
		if m.Entries[1].Range != (Range{500, 1000}) {
			t.Fatalf("expected the join to take [500, 1000): %+v", m.Entries)
		}
		if cons.Mode == Sequential { // each key is updated by one worker: factor 1 - lr
			checkOracle(t, res, norm2(target[0:500]), 1-lr, iters)
		} else if res.maxStaleness > 1 {
			t.Fatalf("bounded tau=1: staleness %d across the join", res.maxStaleness)
		}
	}
}

// Graceful removal is tested for exactly-once in eventual mode (elastic_test.go).
// In sequential and bounded modes it is a known limitation: after a removal the
// neighbour receives a stale worker's iteration in two pieces (its own part,
// then the re-routed part for the absorbed range) and may complete the barrier
// on the first piece, applying the second late. Fixing it needs the client's
// map version in each request so the neighbour can count only complete
// arrivals; see the Part E report.

// The window between a join's transfer and the publication of the new map:
// stale workers must learn of the change from the old owner's replies (it
// adopts the new map version at the finish), or they can block in a pull
// before ever sending the new server a catch-up. The hook widens the window.
func TestJoinCatchUpWithSlowPublish(t *testing.T) {
	joinPublishDelay = 300 * time.Millisecond
	defer func() { joinPublishDelay = 0 }()
	const n, iters, lr = 2000, 20, 0.1
	blocks := []Range{{0, 500}, {500, 1000}, {1000, 1500}, {1500, 2000}}
	lc := seqCluster(t, 2, n, lr)
	target := targetVector(n)
	res := emulate(t, lc, target, blocks, iters, Consistency{Mode: Sequential}, func(it int) {
		if it == 5 {
			if _, err := lc.AddServer(); err != nil {
				t.Error(err)
			}
		}
	})
	checkOracle(t, res, norm2(target[0:500]), 1-lr, iters)
}

// Sequential barrier work in flight moves with the range: worker 1's pushed
// gradient is buffered (worker 2 has not pushed yet) when a server joins and
// takes those keys; after worker 2 pushes, the moved keys must hold both.
func TestPendingBarrierMovesWithRange(t *testing.T) {
	lc := seqCluster(t, 1, 1000, 1)
	ctx := testContext(t)
	w1, w2 := worker(t, lc, 1), worker(t, lc, 2)
	full := Target{Dense: true, Begin: 0, End: 1000}
	h1 := w1.Push(full, ones(1000), seq(1)) // buffered: worker 2 is missing
	notDoneWithin(t, h1, 50*time.Millisecond, "barrier with one worker missing")
	if _, err := lc.AddServer(); err != nil { // takes [500, max): half of the buffered work
		t.Fatal(err)
	}
	h2 := w2.Push(full, ones(1000), seq(1))
	for _, h := range []*Task[Ack]{h1, h2} {
		if _, err := h.Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	v, err := w1.Pull(full, seq(2)).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	allEqual(t, v.Data, -2, "both workers' iteration-1 gradients, on both servers")
}

// Regression (found by stress-testing the harness in E-4): after two joins,
// two workers with different stale maps must not deadlock. Worker 1 (map v1)
// is rejected by server 0 but buffered at server 1's barrier; worker 2 (map
// v2) is buffered at servers 0 and 2 but rejected by server 1. If a rejected
// part were retried only once all its sibling parts returned, each worker
// would wait for a barrier that needs the other's rejected part.
func TestStaleMapsAfterTwoJoinsDoNotDeadlock(t *testing.T) {
	lc := seqCluster(t, 2, 2000, 1) // [0, 1000) and [1000, max)
	ctx := testContext(t)
	a := worker(t, lc, 1)                     // keeps map v1
	worker(t, lc, 2)                          // registers worker 2
	if _, err := lc.AddServer(); err != nil { // join 1 takes [500, 1000) from server 0
		t.Fatal(err)
	}
	b, err := Connect(lc.ManagerAddr, 2, ConnectOptions{}) // worker 2 with map v2
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	full := Target{Dense: true, Begin: 0, End: 2000}
	ha := a.Push(full, ones(2000), seq(1)) // server 0: NOT_OWNER; server 1: buffered
	notDoneWithin(t, ha, 50*time.Millisecond, "worker 1's push with worker 2 missing")
	if _, err := lc.AddServer(); err != nil { // join 2 takes [1500, max) from server 1
		t.Fatal(err)
	}
	hb := b.Push(full, ones(2000), seq(1)) // servers 0, 2: buffered; server 1: NOT_OWNER
	for _, h := range []*Task[Ack]{ha, hb} {
		if _, err := h.Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	v, err := a.Pull(full, seq(2)).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	allEqual(t, v.Data, -2, "both workers' iteration-1 gradients on all four servers")
	if m := checkMap(t, lc, 4); m.Version != 3 {
		t.Fatalf("map version %d, want 3", m.Version)
	}
}
