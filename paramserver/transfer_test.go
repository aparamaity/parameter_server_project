package paramserver

import (
	"math"
	"math/rand/v2"
	"net"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// newServer starts a managed server that owns nothing yet (a joining server).
func newServer(t *testing.T, width int) (*Store, string) {
	t.Helper()
	s, err := NewStore(width, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Assign(Assignment{Version: 1, Width: width, Rule: SGD(1)}, &Ack{}); err != nil {
		t.Fatal(err)
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	go ServeStore(l, s)
	return s, l.Addr().String()
}

func dial(t *testing.T, addr string, worker uint32) *Client {
	t.Helper()
	c, err := DialWorker(addr, worker)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func TestTransferMovesRangeExactly(t *testing.T) {
	lc := cluster(t, 1, 1000, 1)
	ctx := testContext(t)
	c := connect(t, lc, 1)
	g := make([]float64, 1000)
	for i := range g {
		g[i] = float64(i)
	}
	if _, err := c.Push(Target{Dense: true, Begin: 0, End: 1000}, g, CallOptions{Iteration: 3}).Wait(ctx); err != nil {
		t.Fatal(err)
	}
	sNew, newAddr := newServer(t, 1)
	var rep FetchReply
	if err := sNew.Fetch(FetchArgs{Range: Range{500, 1000}, From: lc.ServerAddrs[0]}, &rep); err != nil {
		t.Fatal(err)
	}
	if rep.SnapshotKeys != 500 || rep.ChangedKeys != 0 {
		t.Fatalf("fetch reply %+v, want 500 snapshot keys and no changes", rep)
	}
	old, nw := dial(t, lc.ServerAddrs[0], 9), dial(t, newAddr, 9)
	if _, err := old.Pull(Target{Dense: true, Begin: 500, End: 1000}).Wait(ctx); CodeOf(err) != CodeNotOwner {
		t.Fatalf("old owner after transfer: got %v, want NOT_OWNER", err)
	}
	if _, err := nw.Pull(Target{Dense: true, Begin: 0, End: 500}).Wait(ctx); CodeOf(err) != CodeNotOwner {
		t.Fatalf("new owner outside R: got %v, want NOT_OWNER", err)
	}
	v, err := nw.Pull(Target{Dense: true, Begin: 500, End: 1000}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range v.Data {
		if x != -float64(500+i) {
			t.Fatalf("key %d on the new owner = %v, want %v", 500+i, x, -float64(500+i))
		}
	}
	if !sNew.clocks.at(700).Equal(vc(1, 3)) || lc.Stores[0].clocks.at(700) != nil {
		t.Fatalf("clocks: new owner %v, old owner %v", sNew.clocks.at(700), lc.Stores[0].clocks.at(700))
	}
	lc.Stores[0].mu.RLock()
	defer lc.Stores[0].mu.RUnlock()
	for k := range lc.Stores[0].weights {
		if k >= 500 && k < 1000 {
			t.Fatalf("old owner still stores key %d", k)
		}
	}
}

// Pushes that keep arriving during the transfer must all end up on the new
// owner exactly once: applied before the snapshot, recorded as changed between
// the phases, or rejected with NOT_OWNER after the finish and re-routed.
func TestPushesDuringTransferAreNotLost(t *testing.T) {
	lc := cluster(t, 1, 1000, 1)
	ctx := testContext(t)
	sNew, newAddr := newServer(t, 1)
	fetchPause = func() { time.Sleep(80 * time.Millisecond) } // hold the window between the phases open
	defer func() { fetchPause = nil }()

	var counts [1000]atomic.Int64
	var rerouted atomic.Int64
	var wg sync.WaitGroup
	stop := make(chan struct{})
	for w := uint32(1); w <= 4; w++ {
		old, nw := dial(t, lc.ServerAddrs[0], w), dial(t, newAddr, w)
		wg.Add(1)
		go func() {
			defer wg.Done()
			r := rand.New(rand.NewPCG(uint64(w), 9))
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				k := 500 + r.Uint64N(500)
				tg := Target{Keys: []uint64{k}}
				_, err := old.Push(tg, []float64{1}).Wait(ctx)
				for CodeOf(err) == CodeNotOwner { // re-route, as the router does after a map refresh
					rerouted.Add(1)
					_, err = nw.Push(tg, []float64{1}).Wait(ctx)
					if CodeOf(err) == CodeNotOwner {
						time.Sleep(time.Millisecond) // the new owner installs R at the end of Fetch
					}
				}
				if err != nil {
					t.Error(err)
					return
				}
				counts[k].Add(1)
			}
		}()
	}
	time.Sleep(40 * time.Millisecond) // pushes are flowing
	var rep FetchReply
	if err := sNew.Fetch(FetchArgs{Range: Range{500, 1000}, From: lc.ServerAddrs[0]}, &rep); err != nil {
		t.Fatal(err)
	}
	time.Sleep(40 * time.Millisecond) // pushes keep flowing to the new owner
	close(stop)
	wg.Wait()

	v, err := dial(t, newAddr, 9).Pull(Target{Dense: true, Begin: 500, End: 1000}).Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	total := int64(0)
	for i, x := range v.Data {
		n := counts[500+i].Load()
		total += n
		if x != -float64(n) {
			t.Fatalf("key %d = %v, but %d pushes were acknowledged", 500+i, x, n)
		}
	}
	if rep.ChangedKeys == 0 || rerouted.Load() == 0 {
		t.Fatalf("test did not exercise both paths: %d keys changed between phases, %d pushes re-routed", rep.ChangedKeys, rerouted.Load())
	}
	t.Logf("%d pushes; %d keys in the snapshot, %d changed between the phases, %d pushes re-routed after the finish",
		total, rep.SnapshotKeys, rep.ChangedKeys, rerouted.Load())
}

func TestTransferErrors(t *testing.T) {
	lc := cluster(t, 2, 1000, 1)
	m, _ := connect(t, lc, 1).Map()
	own0 := m.Entries[0].Range
	s0 := lc.Stores[0]
	if s0Addr := lc.ServerAddrs[0]; m.Entries[0].Addr != s0Addr {
		s0 = lc.Stores[1]
	}
	var d TransferData
	if err := s0.TransferBegin(TransferArgs{Range: Range{own0.End, own0.End + 10}}, &d); CodeOf(err) != CodeNotOwner {
		t.Fatalf("begin on a range not owned: %v", err)
	}
	if err := s0.TransferFinish(TransferArgs{Range: Range{own0.Begin, own0.Begin + 10}}, &d); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("finish without begin: %v", err)
	}
	if err := s0.TransferBegin(TransferArgs{Range: Range{own0.Begin, own0.Begin + 10}}, &d); err != nil {
		t.Fatal(err)
	}
	if err := s0.TransferBegin(TransferArgs{Range: Range{own0.Begin + 5, own0.Begin + 20}}, &d); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("overlapping begin: %v", err)
	}
	standalone, _ := NewStore(1, 1)
	if err := standalone.Fetch(FetchArgs{Range: Range{0, 10}, From: lc.ServerAddrs[0]}, &FetchReply{}); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("fetch on an unassigned server: %v", err)
	}
}

func TestSubtractRangeAndClockSegments(t *testing.T) {
	got := subtractRange([]Range{{0, 100}, {200, 300}}, Range{50, 250})
	if !reflect.DeepEqual(got, []Range{{0, 50}, {250, 300}}) {
		t.Fatalf("subtract: %v", got)
	}
	if got := subtractRange([]Range{{0, math.MaxUint64}}, Range{500, math.MaxUint64}); !reflect.DeepEqual(got, []Range{{0, 500}}) {
		t.Fatalf("subtract tail: %v", got)
	}
	rc := newRangeClocks()
	rc.update(Range{0, 3000}, 1, 4)
	rc.update(Range{1000, 1500}, 2, 7)
	segs := rc.segmentsIn(Range{1200, math.MaxUint64}) // a huge range: only stored blocks are visited
	if len(segs) != 2 || segs[0].Range != (Range{1200, 1500}) || !segs[0].Clock.Equal(vc(1, 4, 2, 7)) ||
		segs[1].Range != (Range{1500, 3000}) {
		t.Fatalf("segmentsIn: %+v", segs)
	}
	other := newRangeClocks()
	for _, sg := range segs {
		other.set(sg.Range, sg.Clock)
	}
	if !other.at(1300).Equal(vc(1, 4, 2, 7)) || !other.at(2000).Equal(vc(1, 4)) || other.at(100) != nil {
		t.Fatal("set did not reproduce the exported clocks")
	}
	rc.clear(Range{1200, math.MaxUint64})
	if rc.at(1300) != nil || !rc.at(1100).Equal(vc(1, 4, 2, 7)) {
		t.Fatal("clear removed the wrong clocks")
	}
}
