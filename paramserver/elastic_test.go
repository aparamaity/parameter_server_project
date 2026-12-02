package paramserver

import (
	"math"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// load runs routed writers that push 1.0 to random keys until stop is closed,
// counting every acknowledged push per key and the retries clients needed.
type load struct {
	counts  []atomic.Int64
	retries atomic.Int64
	stop    chan struct{}
	wg      sync.WaitGroup
}

func startLoad(t *testing.T, lc *LocalCluster, numKeys uint64, writers int) *load {
	t.Helper()
	ld := &load{counts: make([]atomic.Int64, numKeys), stop: make(chan struct{})}
	ctx := testContext(t)
	for w := 1; w <= writers; w++ {
		c := connect(t, lc, uint32(w))
		ld.wg.Add(1)
		go func() {
			defer ld.wg.Done()
			r := rand.New(rand.NewPCG(uint64(w), 11))
			for {
				select {
				case <-ld.stop:
					return
				default:
				}
				keys := map[uint64]bool{}
				for len(keys) < 20 {
					keys[r.Uint64N(numKeys)] = true
				}
				ks := make([]uint64, 0, 20)
				for k := range keys {
					ks = append(ks, k)
				}
				a, err := c.Push(Target{Keys: ks}, ones(len(ks))).Wait(ctx)
				if err != nil {
					t.Error(err)
					return
				}
				ld.retries.Add(int64(a.Retries))
				for _, k := range ks {
					ld.counts[k].Add(1)
				}
			}
		}()
	}
	return ld
}

func (ld *load) finish() { close(ld.stop); ld.wg.Wait() }

// checkExact compares the model with the acknowledged pushes (lr = 1, gradient 1).
func (ld *load) checkExact(t *testing.T, lc *LocalCluster) int64 {
	t.Helper()
	v, err := connect(t, lc, 99).Pull(Target{Dense: true, Begin: 0, End: uint64(len(ld.counts))}).Wait(testContext(t))
	if err != nil {
		t.Fatal(err)
	}
	total := int64(0)
	for k, x := range v.Data {
		n := ld.counts[k].Load()
		total += n
		if x != -float64(n) {
			t.Fatalf("key %d = %v, but %d pushes were acknowledged", k, x, n)
		}
	}
	return total
}

func checkMap(t *testing.T, lc *LocalCluster, wantEntries int) OwnershipMap {
	t.Helper()
	var m OwnershipMap
	if err := lc.Manager.GetMap(struct{}{}, &m); err != nil {
		t.Fatal(err)
	}
	if len(m.Entries) != wantEntries || m.Entries[0].Range.Begin != 0 || m.Entries[len(m.Entries)-1].Range.End != math.MaxUint64 {
		t.Fatalf("map %+v", m)
	}
	for i := 1; i < len(m.Entries); i++ {
		if m.Entries[i].Range.Begin != m.Entries[i-1].Range.End || m.Entries[i].Server == m.Entries[i-1].Server {
			t.Fatalf("entries %d and %d: gap, overlap or unmerged: %+v", i-1, i, m.Entries)
		}
	}
	for _, e := range m.Entries { // every server stores only keys it owns
		s := lc.Stores[e.Server]
		s.mu.RLock()
		for k := range s.weights {
			owned := false
			for _, o := range s.owned {
				owned = owned || o.contains(k)
			}
			if !owned {
				s.mu.RUnlock()
				t.Fatalf("server %d stores key %d outside its ranges %v", e.Server, k, s.owned)
			}
		}
		s.mu.RUnlock()
	}
	return m
}

// E1/E4 in miniature: double the servers (2 -> 4) while clients keep pushing.
func TestJoinUnderLoadIsExactlyOnce(t *testing.T) {
	lc := cluster(t, 2, 2000, 1)
	ld := startLoad(t, lc, 2000, 4)
	time.Sleep(50 * time.Millisecond)
	for i := 0; i < 2; i++ {
		if _, err := lc.AddServer(); err != nil {
			t.Fatal(err)
		}
		time.Sleep(50 * time.Millisecond)
	}
	ld.finish()
	total := ld.checkExact(t, lc)
	m := checkMap(t, lc, 4)
	if m.Version != 3 {
		t.Fatalf("map version %d, want 3 (initial + two joins)", m.Version)
	}
	if ld.retries.Load() == 0 {
		t.Fatal("no client ever hit a stale map: the joins were not exercised under load")
	}
	t.Logf("%d pushes, %d retries after stale maps; final map: %+v", total, ld.retries.Load(), m.Entries)
}

// E2: remove a server gracefully while clients keep pushing.
func TestGracefulRemoveUnderLoadIsExactlyOnce(t *testing.T) {
	lc := cluster(t, 3, 3000, 1)
	ld := startLoad(t, lc, 3000, 4)
	time.Sleep(50 * time.Millisecond)
	if err := lc.RemoveServer(1); err != nil {
		t.Fatal(err)
	}
	time.Sleep(50 * time.Millisecond)
	ld.finish()
	total := ld.checkExact(t, lc)
	m := checkMap(t, lc, 2) // server 1's range merged into its left neighbour
	for _, e := range m.Entries {
		if e.Server == 1 {
			t.Fatalf("removed server still in the map: %+v", m.Entries)
		}
	}
	lc.Stores[1].mu.RLock()
	stored, owned := len(lc.Stores[1].weights), len(lc.Stores[1].owned)
	lc.Stores[1].mu.RUnlock()
	if stored != 0 || owned != 0 {
		t.Fatalf("removed server still stores %d keys and owns %d ranges", stored, owned)
	}
	var st ClusterStats
	if err := lc.Manager.Stats(struct{}{}, &st); err != nil || len(st.Servers) != 2 {
		t.Fatalf("stats after removal: %d servers, err %v", len(st.Servers), err)
	}
	t.Logf("%d pushes, %d retries after stale maps", total, ld.retries.Load())
}

// Joins and removals in sequence keep the map consistent and the data exact.
func TestJoinThenRemove(t *testing.T) {
	lc := cluster(t, 2, 2000, 1)
	ld := startLoad(t, lc, 2000, 3)
	time.Sleep(30 * time.Millisecond)
	id, err := lc.AddServer()
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(30 * time.Millisecond)
	if err := lc.RemoveServer(0); err != nil { // the first range's owner: its neighbour is on the right
		t.Fatal(err)
	}
	time.Sleep(30 * time.Millisecond)
	ld.finish()
	ld.checkExact(t, lc)
	m := checkMap(t, lc, 2)
	if m.Entries[0].Server == 0 || (m.Entries[0].Server != id && m.Entries[1].Server != id) {
		t.Fatalf("unexpected owners after join and removal: %+v", m.Entries)
	}
}

func TestRemoveErrors(t *testing.T) {
	lc := cluster(t, 1, 100, 1)
	if err := lc.RemoveServer(5); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("unknown server: %v", err)
	}
	if err := lc.RemoveServer(0); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("removing the last server must be refused: %v", err)
	}
}
