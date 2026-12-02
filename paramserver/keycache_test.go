package paramserver

import (
	"math/rand/v2"
	"reflect"
	"testing"
)

// runSparse does `iters` rounds of pull(K) -> push(K, g) with deps=[pull] on
// random sparse key sets, and returns the final model and bytes sent.
func runSparse(t *testing.T, opts ConnectOptions, iters int) ([]float64, int64, ClusterStats) {
	t.Helper()
	return runSparseZeroBelow(t, opts, iters, 0)
}

// runSparseZeroBelow is runSparse with gradient entries below zeroBelow set to 0
// before pushing (the reference for the threshold filter).
func runSparseZeroBelow(t *testing.T, opts ConnectOptions, iters int, zeroBelow float64) ([]float64, int64, ClusterStats) {
	t.Helper()
	lc := cluster(t, 3, 3000, 1)
	c, err := Connect(lc.ManagerAddr, 1, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ctx := testContext(t)
	r := rand.New(rand.NewPCG(5, 6)) // same key sets in both runs
	for it := 0; it < iters; it++ {
		keys := r.Perm(3000)[:200]
		ks := make([]uint64, len(keys))
		g := make([]float64, len(keys))
		for i, k := range keys {
			ks[i], g[i] = uint64(k), float64(k%7)/3 // not exact in float32, so f32 really rounds
			if g[i] < zeroBelow {
				g[i] = 0
			}
		}
		hp := c.Pull(Target{Keys: ks})
		if _, err := hp.Wait(ctx); err != nil {
			t.Fatal(err)
		}
		if _, err := c.Push(Target{Keys: ks}, g, CallOptions{Deps: []Waiter{hp}}).Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	v, err := c.Pull(Target{Dense: true, Begin: 0, End: 3000}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	st, err := c.Stats()
	if err != nil {
		t.Fatal(err)
	}
	return v.Data, c.BytesSent() + c.BytesReceived(), st
}

func sumStats(st ClusterStats) (hits, misses int64) {
	for _, s := range st.Servers {
		hits, misses = hits+s.KeyCacheHits, misses+s.KeyCacheMisses
	}
	return
}

// Key caching must not change the result, and must reduce the bytes on the wire.
func TestKeyCacheSameModelFewerBytes(t *testing.T) {
	base, baseBytes, baseStats := runSparse(t, ConnectOptions{}, 30)
	opt, optBytes, optStats := runSparse(t, ConnectOptions{KeyCache: true}, 30)
	if !reflect.DeepEqual(base, opt) {
		t.Fatal("key caching changed the final model")
	}
	if h, m := sumStats(baseStats); h != 0 || m != 0 {
		t.Fatalf("baseline used the key cache: hits %d misses %d", h, m)
	}
	hits, misses := sumStats(optStats)
	if hits != 30*3 || misses != 0 { // every push part (3 servers x 30 pushes) found its keys
		t.Fatalf("hits %d misses %d, want 90 and 0", hits, misses)
	}
	if optBytes >= baseBytes {
		t.Fatalf("key caching sent %d bytes, baseline %d", optBytes, baseBytes)
	}
	t.Logf("wire bytes: baseline %d, key cache %d, saving %.1f%%", baseBytes, optBytes, 100*(1-float64(optBytes)/float64(baseBytes)))
}

// A push whose keys are not cached (no pull first) is rejected with
// KEY_CACHE_MISS, resent with its keys, and applied exactly once.
func TestKeyCacheMissIsResentOnce(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	c, err := Connect(lc.ManagerAddr, 1, ConnectOptions{KeyCache: true})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ctx := testContext(t)
	keys := []uint64{3, 600, 7}
	for i := 0; i < 2; i++ { // the second push finds the list cached by the resend
		if _, err := c.Push(Target{Keys: keys}, []float64{1, 1, 1}).Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	v, err := c.Pull(Target{Keys: keys}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(v.Data, []float64{-2, -2, -2}) {
		t.Fatalf("got %v, want each key pushed exactly twice", v.Data)
	}
	st, _ := c.Stats()
	if hits, misses := sumStats(st); misses != 2 || hits != 2 {
		t.Fatalf("hits %d misses %d: want the first push of each part to miss and the second to hit", hits, misses)
	}
}

// Caches are per worker: another worker cannot use (or be confused by) them.
func TestKeyCacheIsPerWorker(t *testing.T) {
	lc := cluster(t, 1, 100, 1)
	ctx := testContext(t)
	a, err := Connect(lc.ManagerAddr, 1, ConnectOptions{KeyCache: true})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := Connect(lc.ManagerAddr, 2, ConnectOptions{KeyCache: true})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	keys := []uint64{10, 20}
	if _, err := a.Pull(Target{Keys: keys}).Wait(ctx); err != nil { // caches for worker 1 only
		t.Fatal(err)
	}
	if _, err := b.Push(Target{Keys: keys}, []float64{1, 1}).Wait(ctx); err != nil { // worker 2 must miss, then resend
		t.Fatal(err)
	}
	st, _ := a.Stats()
	if hits, misses := sumStats(st); hits != 0 || misses != 1 {
		t.Fatalf("hits %d misses %d, want 0 and 1", hits, misses)
	}
}

func TestKeyCacheEvictsOldestAndChecksCount(t *testing.T) {
	var c keyCache
	for i := 0; i < keyCacheSize+1; i++ {
		c.put(uint64(i+1), []uint64{uint64(i)})
	}
	if _, ok := c.get(1, 1); ok {
		t.Fatal("oldest entry not evicted")
	}
	if _, ok := c.get(keyCacheSize+1, 1); !ok {
		t.Fatal("newest entry missing")
	}
	if _, ok := c.get(keyCacheSize+1, 2); ok {
		t.Fatal("a wrong key count must not match")
	}
	if keySig([]uint64{1, 2}) == keySig([]uint64{2, 1}) || keySig(nil) == 0 {
		t.Fatal("signature must depend on order and never be 0")
	}
}

// NoEcho: the server leaves the keys out of the reply (they are pure overhead),
// while the routed client still returns them to the caller in order.
func TestNoEchoOmitsKeysOnTheWire(t *testing.T) {
	lc := cluster(t, 1, 100, 1)
	direct, err := DialWorker(lc.ServerAddrs[0], 3)
	if err != nil {
		t.Fatal(err)
	}
	defer direct.Close()
	var v Values
	req := PullRequest{Target: Target{Keys: []uint64{4, 9}}, Worker: 3, KeySig: keySig([]uint64{4, 9}), NoEcho: true}
	if err := direct.rpc.Call("ParameterServer.Pull", req, &v); err != nil {
		t.Fatal(err)
	}
	if v.Keys != nil || len(v.Data) != 2 {
		t.Fatalf("NoEcho reply carried keys %v (data %v)", v.Keys, v.Data)
	}
	c, err := Connect(lc.ManagerAddr, 4, ConnectOptions{KeyCache: true})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	got, err := c.Pull(Target{Keys: []uint64{9, 4}}).Wait(testContext(t))
	if err != nil || !reflect.DeepEqual(got.Keys, []uint64{9, 4}) {
		t.Fatalf("routed pull returned keys %v err %v", got.Keys, err)
	}
}
