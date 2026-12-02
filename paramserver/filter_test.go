package paramserver

import (
	"reflect"
	"testing"
	"time"
)

func TestFilterPartCases(t *testing.T) {
	sparse := Target{Keys: []uint64{10, 20, 30, 40}}
	g := []float64{0.01, 5, -0.02, -3} // keys 20 and 40 pass a threshold of 0.1

	if r := filterPart(sparse, g, 1, 0, false); !reflect.DeepEqual(r.target, sparse) || r.dropped != 0 {
		t.Fatalf("threshold 0 must not filter: %+v", r)
	}
	r := filterPart(sparse, g, 1, 0.1, false)
	if !reflect.DeepEqual(r.target.Keys, []uint64{20, 40}) || !reflect.DeepEqual(r.values, []float64{5, -3}) || r.dropped != 2 {
		t.Fatalf("sparse: %+v", r)
	}
	r = filterPart(sparse, g, 1, 0.1, true) // key cache: keep the list, send a mask
	if !reflect.DeepEqual(r.target, sparse) || !reflect.DeepEqual(r.mask, []byte{0b1010}) || !reflect.DeepEqual(r.values, []float64{5, -3}) {
		t.Fatalf("sparse + key cache: %+v", r)
	}
	if kept, err := applyMask(sparse.Keys, r.mask); err != nil || !reflect.DeepEqual(kept, []uint64{20, 40}) {
		t.Fatalf("applyMask: %v %v", kept, err)
	}
	dense := Target{Dense: true, Begin: 100, End: 104}
	r = filterPart(dense, g, 1, 0.1, false) // 2 of 4 kept: 2*(1+1) = 4 is not < 4, so keep dense with zeros
	if !r.target.Dense || !reflect.DeepEqual(r.values, []float64{0, 5, 0, -3}) {
		t.Fatalf("dense, half kept: %+v", r)
	}
	r = filterPart(dense, []float64{0, 0, 0, 9}, 1, 0.1, false) // 1 of 4 kept: sparse is smaller
	if r.target.Dense || !reflect.DeepEqual(r.target.Keys, []uint64{103}) || !reflect.DeepEqual(r.values, []float64{9}) {
		t.Fatalf("dense, one kept: %+v", r)
	}
	w2 := filterPart(Target{Keys: []uint64{1, 2}}, []float64{0, 0.5, 0, 0.01}, 2, 0.1, false) // width 2: any entry counts
	if !reflect.DeepEqual(w2.target.Keys, []uint64{1}) {
		t.Fatalf("width 2: %+v", w2)
	}
	if _, err := applyMask([]uint64{1, 2, 3}, []byte{1, 0}); CodeOf(err) != CodeInvalidArgument {
		t.Fatal("a mask of the wrong length must be rejected")
	}
}

// Filtering with threshold th must give exactly the model obtained by sending
// the gradients with entries below th set to 0, with fewer bytes; with key
// caching the keep-mask must keep every push a cache hit.
func TestFilterEqualsZeroedGradients(t *testing.T) {
	for _, kc := range []bool{false, true} {
		ref, refBytes, _ := runSparseZeroBelow(t, ConnectOptions{KeyCache: kc}, 30, 0.5)
		got, gotBytes, st := runSparse(t, ConnectOptions{KeyCache: kc, FilterThreshold: 0.5}, 30)
		if !reflect.DeepEqual(ref, got) {
			t.Fatalf("key cache %v: filtered model differs from the zeroed-gradient reference", kc)
		}
		if gotBytes >= refBytes {
			t.Fatalf("key cache %v: filter sent %d bytes, reference %d", kc, gotBytes, refBytes)
		}
		if hits, misses := sumStats(st); kc && (misses != 0 || hits != 90) {
			t.Fatalf("filter + key cache: hits %d misses %d, want 90 and 0", hits, misses)
		}
		t.Logf("key cache %v: zeroed reference %d bytes, filter %d bytes (saving %.1f%%)", kc, refBytes, gotBytes,
			100*(1-float64(gotBytes)/float64(refBytes)))
	}
}

// A push whose every entry is filtered still reaches the servers (as an empty
// push), so a sequential barrier is not stalled by it.
func TestFullyFilteredPushStillCompletesBarrier(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	ctx := testContext(t)
	var ws []*Client
	for id := uint32(1); id <= 2; id++ {
		c, err := Connect(lc.ManagerAddr, id, ConnectOptions{Register: true, FilterThreshold: 10})
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		ws = append(ws, c)
	}
	full := Target{Dense: true, Begin: 0, End: 1000}
	h1 := ws[0].Push(full, ones(1000), seq(1)) // |1| < 10: everything filtered
	h2 := ws[1].Push(full, ones(1000), seq(1))
	done := make(chan error, 2)
	for _, h := range []*Task[Ack]{h1, h2} {
		go func() { a, err := h.Wait(ctx); _ = a; done <- err }()
	}
	for i := 0; i < 2; i++ {
		select {
		case err := <-done:
			if err != nil {
				t.Fatal(err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("barrier stalled: a fully filtered push never arrived")
		}
	}
	if a, _ := h1.Wait(ctx); a.Dropped != 1000 {
		t.Fatalf("dropped %d keys, want 1000", a.Dropped)
	}
	v, err := ws[0].Pull(full, seq(2)).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	allEqual(t, v.Data, 0, "fully filtered pushes must not change the model")
}

// With key caching, a keep-mask must select from the cached list without
// replacing it: pushing the same key set again (different keys filtered) must
// still hit the cache. Caching the masked subset would make it miss.
func TestFilteredPushKeepsFullListCached(t *testing.T) {
	lc := cluster(t, 1, 100, 1)
	ctx := testContext(t)
	c, err := Connect(lc.ManagerAddr, 1, ConnectOptions{KeyCache: true, FilterThreshold: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	keys := Target{Keys: []uint64{1, 2, 3, 4}}
	if _, err := c.Pull(keys).Wait(ctx); err != nil {
		t.Fatal(err)
	}
	for _, g := range [][]float64{{1, 0, 1, 0}, {0, 1, 0, 1}} { // filters different keys each time
		if _, err := c.Push(keys, g).Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	st, _ := c.Stats()
	if hits, misses := sumStats(st); hits != 2 || misses != 0 {
		t.Fatalf("hits %d misses %d, want 2 and 0", hits, misses)
	}
	v, err := c.Pull(keys).Wait(ctx)
	if err != nil || !reflect.DeepEqual(v.Data, []float64{-1, -1, -1, -1}) {
		t.Fatalf("got %v err %v, want each key updated once", v.Data, err)
	}
}
