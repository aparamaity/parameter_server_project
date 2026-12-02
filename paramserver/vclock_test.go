package paramserver

import (
	"math"
	"math/rand/v2"
	"testing"
)

func vc(pairs ...uint64) VClock { // vc(w1, it1, w2, it2, ...)
	var c VClock
	for i := 0; i < len(pairs); i += 2 {
		c = c.with(uint32(pairs[i]), pairs[i+1])
	}
	return c
}

func TestVClockOrder(t *testing.T) {
	a, b := vc(1, 3, 2, 2), vc(1, 2, 2, 3) // <3,2> vs <2,3>: the lecture's concurrent example
	if !a.Concurrent(b) || a.LessOrEqual(b) || b.LessOrEqual(a) {
		t.Fatal("<3,2> and <2,3> must be concurrent")
	}
	if m := a.Max(b); !m.Equal(vc(1, 3, 2, 3)) || !a.LessOrEqual(m) || !b.LessOrEqual(m) {
		t.Fatalf("max = %v", m)
	}
	if !VClock(nil).Equal(vc(5, 0)) || vc(1, 1).Get(9) != 0 {
		t.Fatal("missing components must read as 0")
	}
	orig := vc(1, 1)
	_ = orig.with(1, 7) // copy-on-write: the original must not change
	if orig.Get(1) != 1 {
		t.Fatal("with modified its receiver")
	}
}

// Brief Figure 4: two workers, range [0, 100). Clocks split only at push boundaries.
func TestFigure4(t *testing.T) {
	rc := newRangeClocks()
	owned := []Range{{0, 100}}
	rc.update(Range{0, 100}, 1, 4)
	rc.update(Range{0, 100}, 2, 4)
	if n, _ := rc.count(owned); n != 1 {
		t.Fatalf("initial: %d clocks, want 1", n)
	}
	rc.update(Range{20, 60}, 1, 5) // W1 pushes [20, 60)
	if n, _ := rc.count(owned); n != 3 {
		t.Fatalf("after W1: %d clocks, want 3", n)
	}
	rc.update(Range{40, 80}, 2, 5) // W2 pushes [40, 80)
	if n, _ := rc.count(owned); n != 5 {
		t.Fatalf("after W2: %d clocks, want 5", n)
	}
	want := map[uint64]VClock{0: vc(1, 4, 2, 4), 30: vc(1, 5, 2, 4), 50: vc(1, 5, 2, 5), 70: vc(1, 4, 2, 5), 90: vc(1, 4, 2, 4)}
	for k, c := range want {
		if !rc.at(k).Equal(c) {
			t.Fatalf("key %d: clock %v, want %v", k, rc.at(k), c)
		}
	}
	// Once both workers push iteration 6 over the whole range, it is one clock again.
	rc.update(Range{0, 100}, 1, 6)
	rc.update(Range{0, 100}, 2, 6)
	// The logical count joins equal neighbours anyway; the physical merge is what
	// keeps memory bounded, so check the stored segments too.
	// Storage block 0 is [0, 1024): one segment for [0, 100), one for the untouched rest.
	if n, phys := rc.count(owned); n != 1 || phys != 2 {
		t.Fatalf("after full pushes: %d clocks and %d stored segments, want 1 and 2 (equal neighbours merge)", n, phys)
	}
}

// Block edges are a storage detail: they must never inflate the reported count.
func TestCountJoinsAcrossBlocks(t *testing.T) {
	rc := newRangeClocks()
	owned := []Range{{0, 10 * clockBlock}}
	if n, _ := rc.count(owned); n != 1 {
		t.Fatalf("untouched range: %d clocks, want 1 (one per partition)", n)
	}
	rc.update(Range{0, 10 * clockBlock}, 1, 1) // spans 10 blocks
	if n, phys := rc.count(owned); n != 1 || phys != 10 {
		t.Fatalf("full push: logical %d (want 1), physical %d (want 10)", n, phys)
	}
	rc.update(Range{clockBlock - 5, clockBlock + 5}, 2, 1) // straddles a block edge
	if n, _ := rc.count(owned); n != 3 {
		t.Fatalf("straddling push: %d clocks, want 3", n)
	}
	// The last server owns up to MaxUint64; an untouched tail is one zero-clock segment.
	if n, _ := rc.count([]Range{{0, math.MaxUint64}}); n != 4 {
		t.Fatalf("with untouched tail: %d clocks, want 4", n)
	}
}

// The C3 claim in miniature: range pushes keep the count small, random single keys make it grow.
func TestRangeHeavyVersusSingleKeyGrowth(t *testing.T) {
	owned := []Range{{0, 100_000}}
	ranges, keys := newRangeClocks(), newRangeClocks()
	r := rand.New(rand.NewPCG(1, 2))
	for it := uint64(1); it <= 50; it++ {
		for w := uint32(1); w <= 4; w++ {
			ranges.update(Range{0, 100_000}, w, it) // every worker pushes the whole range
			ks := make([]uint64, 200)
			for i := range ks {
				ks[i] = r.Uint64N(100_000)
			}
			keys.updateKeys(ks, w, it)
		}
	}
	nr, _ := ranges.count(owned)
	nk, _ := keys.count(owned)
	if nr != 1 || nk < 10_000 {
		t.Fatalf("range-heavy: %d clocks (want 1); single-key: %d clocks (want >= 10000)", nr, nk)
	}
}

func TestMaxOverAndSparseRuns(t *testing.T) {
	rc := newRangeClocks()
	rc.updateKeys([]uint64{7, 5, 6, 20}, 1, 3) // 5,6,7 form one run; 20 another
	if n, _ := rc.count([]Range{{0, 100}}); n != 5 {
		t.Fatalf("%d clocks, want 5: [0,5) [5,8) [8,20) [20,21) [21,100)", n)
	}
	rc.update(Range{50, 60}, 2, 9)
	if m := rc.maxOver(Target{Dense: true, Begin: 0, End: 100}, nil); !m.Equal(vc(1, 3, 2, 9)) {
		t.Fatalf("maxOver dense = %v", m)
	}
	if m := rc.maxOver(Target{Keys: []uint64{6}}, []uint64{6}); !m.Equal(vc(1, 3)) {
		t.Fatalf("maxOver key 6 = %v", m)
	}
}

// End to end through a 4-server cluster: initial count, clocks in replies,
// duplicates do not advance clocks, and range vs single-key growth.
func TestClocksThroughCluster(t *testing.T) {
	lc := cluster(t, 4, 4000, 1)
	c, ctx := connect(t, lc, 3), testContext(t)
	st, err := c.Stats()
	if err != nil || st.Clocks != 4 || len(st.Servers) != 4 {
		t.Fatalf("initial stats %+v err %v: want one clock per server partition (4)", st, err)
	}
	ack, err := c.Push(Target{Dense: true, Begin: 0, End: 4000}, ones(4000), CallOptions{Iteration: 7}).Wait(ctx)
	if err != nil || !ack.Clock.Equal(vc(3, 7)) {
		t.Fatalf("push ack clock %v err %v, want <w3:7>", ack.Clock, err)
	}
	// One clock per server, plus one: the last server owns [3000, 2^64), and the
	// untouched keys above 4000 keep the zero clock, a separate segment.
	if st, _ := c.Stats(); st.Clocks != 5 {
		t.Fatalf("after a full-range push: %d clocks, want 5 (one per server + the untouched tail)", st.Clocks)
	}
	v, err := c.Pull(Target{Keys: []uint64{5, 3999}}).Wait(ctx)
	if err != nil || !v.Clock.Equal(vc(3, 7)) {
		t.Fatalf("pull clock %v err %v", v.Clock, err)
	}
	// A duplicate (same task id) must neither apply nor advance the clock.
	direct, err := DialWorker(lc.ServerAddrs[0], 4)
	if err != nil {
		t.Fatal(err)
	}
	defer direct.Close()
	m, _ := c.Map()
	var own0 Range
	for _, e := range m.Entries {
		if e.Addr == lc.ServerAddrs[0] {
			own0 = e.Range
		}
	}
	req := PushRequest{Target: Target{Keys: []uint64{own0.Begin}}, Values: []float64{1}, Task: TaskID{Worker: 4, Seq: 1}, Iteration: 9}
	var a1, a2 Ack
	if err := direct.rpc.Call("ParameterServer.Push", req, &a1); err != nil {
		t.Fatal(err)
	}
	req.Iteration = 99 // same task id, later iteration: must be ignored entirely
	if err := direct.rpc.Call("ParameterServer.Push", req, &a2); err != nil || !a2.Duplicate {
		t.Fatalf("second copy: duplicate=%v err=%v", a2.Duplicate, err)
	}
	if got := a2.Clock.Get(4); got != 9 {
		t.Fatalf("duplicate advanced worker 4's clock to %d, want 9", got)
	}
	// Random single keys make the count grow.
	r := rand.New(rand.NewPCG(3, 4))
	for it := uint64(8); it < 18; it++ {
		ks := make([]uint64, 0, 100)
		seen := map[uint64]bool{}
		for len(ks) < 100 {
			if k := r.Uint64N(4000); !seen[k] {
				seen[k] = true
				ks = append(ks, k)
			}
		}
		if _, err := c.Push(Target{Keys: ks}, ones(100), CallOptions{Iteration: it}).Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	if st, _ := c.Stats(); st.Clocks < 500 {
		t.Fatalf("after 1000 random single-key updates: %d clocks, expected it to grow past 500", st.Clocks)
	}
}
