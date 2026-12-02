package paramserver

import (
	"math"
	"reflect"
	"sync"
	"testing"
	"time"
)

func cluster(t *testing.T, servers int, numKeys uint64, width int) *LocalCluster {
	t.Helper()
	lc, err := StartLocalCluster(servers, numKeys, width, SGD(1))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lc.Close)
	return lc
}

func connect(t *testing.T, lc *LocalCluster, worker uint32) *Client {
	t.Helper()
	c, err := Connect(lc.ManagerAddr, worker)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func TestMapCoversKeySpace(t *testing.T) {
	lc := cluster(t, 4, 1000, 1)
	m, _ := connect(t, lc, 1).Map()
	if m.Version != 1 || len(m.Entries) != 4 || m.Entries[0].Range.Begin != 0 || m.Entries[3].Range.End != math.MaxUint64 {
		t.Fatalf("unexpected map %+v", m)
	}
	for i := 1; i < len(m.Entries); i++ {
		if m.Entries[i].Range.Begin != m.Entries[i-1].Range.End {
			t.Fatalf("gap or overlap between entries %d and %d: %+v", i-1, i, m.Entries)
		}
	}
}

// C1: a range spanning several servers becomes several sub-requests whose results are merged,
// and every server stores only keys it owns.
func TestRangeSpanningServersIsSplitAndMerged(t *testing.T) {
	lc := cluster(t, 4, 1000, 1)
	c, ctx := connect(t, lc, 1), testContext(t)
	g := make([]float64, 800)
	for i := range g {
		g[i] = float64(100 + i) // gradient = key, so w[k] = -k for k in [100, 900)
	}
	if _, err := c.Push(Target{Dense: true, Begin: 100, End: 900}, g).Wait(ctx); err != nil {
		t.Fatal(err)
	}
	v, err := c.Pull(Target{Dense: true, Begin: 0, End: 1000}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for k := 0; k < 1000; k++ {
		want := 0.0
		if k >= 100 && k < 900 {
			want = -float64(k)
		}
		if v.Data[k] != want || v.Keys[k] != uint64(k) {
			t.Fatalf("key %d: got (%d, %v), want %v", k, v.Keys[k], v.Data[k], want)
		}
	}
	m, _ := c.Map()
	for i, s := range lc.Stores {
		s.mu.RLock()
		n := len(s.weights)
		for k := range s.weights {
			if !m.Entries[i].Range.contains(k) {
				t.Errorf("server %d stores key %d outside its range %+v", i, k, m.Entries[i].Range)
			}
		}
		s.mu.RUnlock()
		r := m.Entries[i].Range // expected: the overlap of [100, 900) with this server's range
		if want := int(min(r.End, 900)) - int(max(r.Begin, 100)); n != want {
			t.Errorf("server %d holds %d keys, want %d", i, n, want)
		}
	}
}

func TestSparseKeysMergedInCallerOrder(t *testing.T) {
	lc := cluster(t, 3, 999, 2)
	c, ctx := connect(t, lc, 1), testContext(t)
	keys := []uint64{950, 3, 512, 260, 7, 1 << 40}
	g := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	if _, err := c.Push(Target{Keys: keys}, g).Wait(ctx); err != nil {
		t.Fatal(err)
	}
	v, err := c.Pull(Target{Keys: keys}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{-1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12}
	if !reflect.DeepEqual(v.Keys, keys) || !reflect.DeepEqual(v.Data, want) || v.Width != 2 {
		t.Fatalf("got keys %v data %v width %d", v.Keys, v.Data, v.Width)
	}
}

// A server rejects keys it does not own, and the rejection changes nothing.
func TestServerRejectsUnownedKeys(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	direct, err := DialWorker(lc.ServerAddrs[0], 9) // bypass routing: talk to server 0 itself
	if err != nil {
		t.Fatal(err)
	}
	defer direct.Close()
	ctx := testContext(t)
	if _, err := direct.Push(Target{Keys: []uint64{10, 999}}, []float64{1, 1}).Wait(ctx); CodeOf(err) != CodeNotOwner {
		t.Fatalf("push to wrong server: got %v, want NOT_OWNER", err)
	}
	if _, err := direct.Pull(Target{Dense: true, Begin: 0, End: 1000}).Wait(ctx); CodeOf(err) != CodeNotOwner {
		t.Fatalf("pull across servers: got %v, want NOT_OWNER", err)
	}
	lc.Stores[0].mu.RLock()
	defer lc.Stores[0].mu.RUnlock()
	if len(lc.Stores[0].weights) != 0 {
		t.Fatal("a rejected push changed the store")
	}
}

// C2: a client with a stale map is told NOT_OWNER, refreshes from the manager and retries.
func TestStaleMapIsRefreshed(t *testing.T) {
	lc := cluster(t, 4, 1000, 1)
	c, ctx := connect(t, lc, 1), testContext(t)
	c.router.mu.Lock()
	good := c.router.m
	c.router.m = OwnershipMap{Version: 0, Width: 1, Entries: []MapEntry{ // pretend server 0 owns everything
		{Range: Range{0, math.MaxUint64}, Server: 0, Addr: good.Entries[0].Addr}}}
	c.router.mu.Unlock()

	ack, err := c.Push(Target{Dense: true, Begin: 0, End: 1000}, ones(1000)).Wait(ctx)
	if err != nil || ack.Retries < 1 {
		t.Fatalf("push with stale map: err=%v retries=%d (want success after >= 1 retry)", err, ack.Retries)
	}
	if m, _ := c.Map(); m.Version != 1 || len(m.Entries) != 4 {
		t.Fatalf("map not refreshed: %+v", m)
	}
	v, err := c.Pull(Target{Dense: true, Begin: 0, End: 1000}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for k, x := range v.Data {
		if x != -1 {
			t.Fatalf("key %d = %v: the retried push was lost or applied twice", k, x)
		}
	}
}

// Concurrent routed pushes from several clients aggregate exactly.
func TestConcurrentRoutedPushes(t *testing.T) {
	lc := cluster(t, 4, 1000, 1)
	ctx := testContext(t)
	var wg sync.WaitGroup
	for w := uint32(1); w <= 8; w++ {
		c := connect(t, lc, w)
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				if _, err := c.Push(Target{Dense: true, Begin: 0, End: 1000}, ones(1000)).Wait(ctx); err != nil {
					t.Error(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	v, err := connect(t, lc, 99).Pull(Target{Dense: true, Begin: 0, End: 1000}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for k, x := range v.Data {
		if x != -400 {
			t.Fatalf("key %d = %v, want -400", k, x)
		}
	}
}

// Caller errors are final: they are never retried.
func TestRoutedInvalidArgumentsAreNotRetried(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	c, ctx := connect(t, lc, 1), testContext(t)
	if _, err := c.Push(Target{Keys: []uint64{1, 2}}, []float64{1}).Wait(ctx); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("length mismatch: got %v", err)
	}
	start := time.Now()
	ack, err := c.Push(Target{Keys: []uint64{3, 3}}, []float64{1, 1}).Wait(ctx)
	if CodeOf(err) != CodeInvalidArgument || ack.Retries != 0 || time.Since(start) > time.Second {
		t.Fatalf("duplicate keys: got %v after %d retries", err, ack.Retries)
	}
}

// Update rules set through the manager reach every server; dependencies still work when routed.
func TestRoutedSetUpdaterAndDependencies(t *testing.T) {
	lc := cluster(t, 3, 300, 1)
	c, ctx := connect(t, lc, 1), testContext(t)
	if _, err := c.SetUpdater(UpdateRule{Name: "sgd", LearningRate: 0.5}).Wait(ctx); err != nil {
		t.Fatal(err)
	}
	h := c.Push(Target{Dense: true, Begin: 0, End: 300}, ones(300))
	v, err := c.Pull(Target{Dense: true, Begin: 0, End: 300}, CallOptions{Deps: []Waiter{h}}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for k, x := range v.Data {
		if x != -0.5 {
			t.Fatalf("key %d = %v, want -0.5 on every server", k, x)
		}
	}
}

func TestConnectBeforeClusterReady(t *testing.T) {
	mgr, err := NewManager(2, 100, 1, SGD(1)) // expects 2 servers, none registered
	if err != nil {
		t.Fatal(err)
	}
	var m OwnershipMap
	if err := mgr.GetMap(struct{}{}, &m); CodeOf(err) != CodeUnavailable {
		t.Fatalf("GetMap before ready: got %v, want UNAVAILABLE", err)
	}
}

func TestSplitAndResplitPositions(t *testing.T) {
	m := OwnershipMap{Width: 1, Entries: []MapEntry{
		{Range: Range{0, 10}, Addr: "a"}, {Range: Range{10, 20}, Addr: "b"}, {Range: Range{20, math.MaxUint64}, Addr: "c"}}}
	dense := m.split(Target{Dense: true, Begin: 5, End: 25}, nil, 1)
	if len(dense) != 3 || dense[1].off != 5 || dense[1].n != 10 || dense[2].target.Begin != 20 {
		t.Fatalf("dense split: %+v %+v %+v", *dense[0], *dense[1], *dense[2])
	}
	sparse := m.split(Target{Keys: []uint64{21, 2, 15, 3}}, []float64{1, 2, 3, 4}, 1)
	if len(sparse) != 3 || !reflect.DeepEqual(sparse[0].pos, []int{0}) || !reflect.DeepEqual(sparse[1].pos, []int{1, 3}) ||
		!reflect.DeepEqual(sparse[1].values, []float64{2, 4}) {
		t.Fatalf("sparse split: %+v %+v", *sparse[0], *sparse[1])
	}
	// The owner of [0, 10) splits in two; resplit must map positions back to the original request.
	m2 := OwnershipMap{Width: 1, Entries: []MapEntry{{Range: Range{0, 3}, Addr: "a"}, {Range: Range{3, math.MaxUint64}, Addr: "d"}}}
	subs := m2.resplit(sparse[1], 1)
	if len(subs) != 2 || !reflect.DeepEqual(subs[0].pos, []int{1}) || !reflect.DeepEqual(subs[1].pos, []int{3}) {
		t.Fatalf("resplit positions: %+v %+v", *subs[0], *subs[1])
	}
	// A dense middle part ([10, 20), offset 5 in the original request) re-split at 15
	// must keep offsets relative to the original request: 5 and 10.
	m3 := OwnershipMap{Width: 1, Entries: []MapEntry{{Range: Range{0, 15}, Addr: "b"}, {Range: Range{15, math.MaxUint64}, Addr: "e"}}}
	ds := m3.resplit(dense[1], 1)
	if len(ds) != 2 || ds[0].off != 5 || ds[0].n != 5 || ds[1].off != 10 || ds[1].n != 5 {
		t.Fatalf("dense resplit offsets: %+v %+v", *ds[0], *ds[1])
	}
}

// End to end: only the third range of a stale map points at the wrong server, so the
// rejected part starts in the middle of the request; its values must land on the right keys.
func TestStaleMapMiddlePartRerouted(t *testing.T) {
	lc := cluster(t, 4, 1000, 1)
	c, ctx := connect(t, lc, 1), testContext(t)
	c.router.mu.Lock()
	stale := c.router.m
	stale.Version = 0
	stale.Entries = append([]MapEntry(nil), stale.Entries...)
	stale.Entries[2].Addr = stale.Entries[1].Addr // [500, 750) wrongly sent to server 1
	c.router.m = stale
	c.router.mu.Unlock()

	g := make([]float64, 1000)
	for i := range g {
		g[i] = float64(i)
	}
	if ack, err := c.Push(Target{Dense: true, Begin: 0, End: 1000}, g).Wait(ctx); err != nil || ack.Retries < 1 {
		t.Fatalf("err=%v retries=%d", err, ack.Retries)
	}
	// Reinstall the stale map so the pull is also re-routed: offsets matter when merging replies.
	c.router.mu.Lock()
	c.router.m = stale
	c.router.mu.Unlock()
	v, err := c.Pull(Target{Dense: true, Begin: 0, End: 1000}).Wait(ctx)
	if err != nil || v.Retries < 1 {
		t.Fatalf("pull with stale map: err=%v retries=%d", err, v.Retries)
	}
	for k, x := range v.Data {
		if x != -float64(k) {
			t.Fatalf("key %d = %v, want %v (re-routed values landed on the wrong keys)", k, x, -float64(k))
		}
	}
}

func ones(n int) []float64 {
	g := make([]float64, n)
	for i := range g {
		g[i] = 1
	}
	return g
}
