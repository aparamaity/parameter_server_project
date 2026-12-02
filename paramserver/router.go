package paramserver

import (
	"net"
	"net/rpc"
	"sync"
	"sync/atomic"
	"time"
)

// Routing limits. A part that keeps hitting stale maps or unreachable servers
// gives up after maxAttempts attempts or callTimeout, whichever comes first.
const (
	maxAttempts = 12
	callTimeout = 30 * time.Second
)

// ConnectOptions tune a routed client. All fields are optional.
type ConnectOptions struct {
	// RewriteAddr maps a server address from the ownership map to the address
	// actually dialled. The harness uses it to insert link-delay proxies.
	RewriteAddr func(serverAddr string) string
	// ReadyTimeout bounds how long Connect waits for the cluster to publish a map.
	ReadyTimeout time.Duration
	// Register makes this client an active worker (Part C4): servers then wait
	// for its pushes in sequential and bounded modes. Observers leave it false.
	Register bool
	// StartIteration is the first iteration a registered worker takes part in (default 1).
	StartIteration uint64
	// KeyCache (Part D): pulls send each sparse part's keys with a signature and
	// ask the server not to echo them; pushes then send only the signature.
	KeyCache bool
	// Precision (Part D): how pushed gradients and pulled values travel.
	Precision Precision
	// FilterThreshold (Part D): keys whose gradient entries all have magnitude
	// below it are not pushed (treated as a zero gradient). 0 disables it.
	FilterThreshold float64
}

// router hides where keys live (brief C1): it caches the ownership map, splits
// each request by owner, sends the parts in parallel, merges the replies in the
// caller's order, and refreshes the map when a server answers NOT_OWNER.
type router struct {
	managerAddr string
	worker      uint32
	seq         *atomic.Uint64
	rewrite     func(string) string
	keyCache    bool
	precision   Precision
	threshold   float64

	mu       sync.Mutex
	m        OwnershipMap
	mgr      *rpc.Client
	conns    map[string]*serverConn
	counters []*countingConn // every connection ever opened, for byte totals

	refreshMu sync.Mutex // one map refresh at a time

	// Part E3 catch-up state (guarded by cuMu): which of this worker's pushes
	// have completed, and from which iteration on each server is ticked by
	// every push (the first push split with a map containing it).
	cuMu   sync.Mutex
	cuCons Consistency
	cuDone seqSet            // completed pushes; cuDone.low = all pushes up to it completed
	cuFrom map[string]uint64 // server -> first iteration split with a map containing it
	cuSent map[string]uint64 // server -> highest catch-up sent
}

type serverConn struct {
	rpc *rpc.Client
	cc  *countingConn
}

// Connect returns a routed client for a cluster run by the manager at
// managerAddr (brief 5.2: connect(manager_addr, worker_id, opts)). It waits
// until the manager has published an ownership map.
func Connect(managerAddr string, worker uint32, opts ...ConnectOptions) (*Client, error) {
	var o ConnectOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	if o.ReadyTimeout == 0 {
		o.ReadyTimeout = 10 * time.Second
	}
	c := &Client{worker: worker}
	r := &router{managerAddr: managerAddr, worker: worker, seq: &c.seq, rewrite: o.RewriteAddr, conns: map[string]*serverConn{},
		keyCache: o.KeyCache, precision: o.Precision, threshold: o.FilterThreshold}
	deadline := time.Now().Add(o.ReadyTimeout)
	for {
		err := r.fetchMap()
		if err == nil {
			break
		}
		if time.Now().After(deadline) {
			r.close()
			return nil, err
		}
		time.Sleep(50 * time.Millisecond)
	}
	c.router = r
	if o.Register {
		if err := r.callManager("Manager.RegisterWorker", WorkerArgs{Worker: worker, Start: o.StartIteration}); err != nil {
			r.close()
			return nil, err
		}
	}
	return c, nil
}

func (r *router) callManager(method string, args any) error {
	r.mu.Lock()
	mgr := r.mgr
	r.mu.Unlock()
	if mgr == nil {
		if err := r.fetchMap(); err != nil { // reconnects
			return err
		}
		r.mu.Lock()
		mgr = r.mgr
		r.mu.Unlock()
	}
	var ack Ack
	if err := mgr.Call(method, args, &ack); err != nil {
		return classify(err)
	}
	return nil
}

func (r *router) snapshot() OwnershipMap {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.m // Entries is replaced on refresh, never modified in place
}

// fetchMap asks the manager for the current map and installs it if newer.
func (r *router) fetchMap() error {
	r.mu.Lock()
	mgr := r.mgr
	r.mu.Unlock()
	if mgr == nil {
		var err error
		if mgr, err = rpc.Dial("tcp", r.managerAddr); err != nil {
			return classify(err)
		}
		r.mu.Lock()
		r.mgr = mgr
		r.mu.Unlock()
	}
	var m OwnershipMap
	if err := mgr.Call("Manager.GetMap", struct{}{}, &m); err != nil {
		e := classify(err)
		if e.Code == CodeUnavailable && e.Err != nil { // connection problem, not "not ready"
			r.mu.Lock()
			r.mgr = nil
			r.mu.Unlock()
			mgr.Close()
		}
		return e
	}
	r.mu.Lock()
	if m.Version > r.m.Version {
		r.m = m
	}
	r.mu.Unlock()
	return nil
}

// refresh fetches a new map unless another goroutine already replaced the one
// this request used (seen), so concurrent NOT_OWNER replies cause one fetch.
func (r *router) refresh(seen uint64) {
	r.refreshMu.Lock()
	defer r.refreshMu.Unlock()
	if r.snapshot().Version > seen {
		return
	}
	_ = r.fetchMap() // on failure the request simply retries with the old map
}

func (r *router) conn(addr string) (*serverConn, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if sc := r.conns[addr]; sc != nil {
		return sc, nil
	}
	dial := addr
	if r.rewrite != nil {
		dial = r.rewrite(addr)
	}
	raw, err := net.DialTimeout("tcp", dial, 5*time.Second)
	if err != nil {
		return nil, classify(err)
	}
	cc := &countingConn{Conn: raw}
	sc := &serverConn{rpc: rpc.NewClient(cc), cc: cc}
	r.conns[addr] = sc
	r.counters = append(r.counters, cc)
	return sc, nil
}

// call makes one RPC to one server; a broken connection is dropped so the next
// attempt redials.
func (r *router) call(addr, method string, args, reply any) error {
	sc, err := r.conn(addr)
	if err != nil {
		return err
	}
	if err := sc.rpc.Call(method, args, reply); err != nil {
		e := classify(err)
		if e.Code == CodeUnavailable {
			r.mu.Lock()
			if r.conns[addr] == sc {
				delete(r.conns, addr)
			}
			r.mu.Unlock()
			sc.rpc.Close()
		}
		return e
	}
	return nil
}

// do runs fn on every part in parallel. A part that fails with NOT_OWNER or
// UNAVAILABLE is retried on its own, as soon as it fails, after refreshing the
// map; any other error is final. It returns the deepest retry round reached.
//
// Parts are retried independently, not in rounds, because in sequential mode a
// part that did arrive is held at its server's barrier until every worker has
// arrived. If a rejected part had to wait for its siblings, two workers with
// stale maps after two joins could each hold the part the other's barrier
// needs: a distributed deadlock (found by stress-testing the harness, Part E4).
//
// Task ids (push): a retry of an unchanged part to the same server keeps its
// sequence number, so a duplicate is suppressed if the first attempt was in
// fact applied. A part re-split after NOT_OWNER gets fresh numbers; that is safe
// because a NOT_OWNER rejection applies nothing (Store.checkOwned runs under the
// update lock).
func (r *router) do(m OwnershipMap, parts []*part, width int, isPush, ticks bool, fn func(*part) error) (retries int, err error) {
	if isPush {
		for _, p := range parts {
			p.seq = r.seq.Add(1)
		}
	}
	deadline := time.Now().Add(callTimeout)
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
		deepest  int
	)
	fail := func(e error) {
		mu.Lock()
		if firstErr == nil {
			firstErr = e
		}
		mu.Unlock()
	}
	var run func(p *part, m OwnershipMap, attempt int)
	run = func(p *part, m OwnershipMap, attempt int) {
		defer wg.Done()
		e := fn(p)
		if e == nil {
			return
		}
		if c := CodeOf(e); (c != CodeNotOwner && c != CodeUnavailable) || attempt+1 >= maxAttempts || time.Now().After(deadline) {
			fail(e)
			return
		}
		mu.Lock()
		deepest = max(deepest, attempt+1)
		mu.Unlock()
		time.Sleep(min(time.Duration(2<<attempt)*time.Millisecond, 200*time.Millisecond))
		r.refresh(m.Version)
		m = r.snapshot()
		subs := m.resplit(p, width)
		if len(subs) == 0 && p.n == 0 {
			subs = []*part{p} // an empty "tick" part: resend it to the same server
		}
		if ticks && p.n > 0 && !hasAddr(subs, p.addr) {
			// Part E3: every key of this part moved to another server, so this
			// server would never hear from us for this iteration: tick it.
			subs = append(subs, &part{addr: p.addr})
		}
		if len(subs) == 1 && subs[0].addr == p.addr {
			subs[0].seq = p.seq // same keys, same server: same task id
		} else if isPush {
			for _, s := range subs {
				s.seq = r.seq.Add(1)
			}
		}
		for _, s := range subs {
			wg.Add(1)
			go run(s, m, attempt+1)
		}
	}
	for _, p := range parts {
		wg.Add(1)
		go run(p, m, 0)
	}
	wg.Wait()
	return deepest, firstErr
}

func targetSize(t Target) (int, error) {
	if t.Dense {
		if t.End < t.Begin || t.End-t.Begin > maxKeys || len(t.Keys) != 0 {
			return 0, errorf(CodeInvalidArgument, "invalid or oversized range [%d, %d)", t.Begin, t.End)
		}
		return int(t.End - t.Begin), nil
	}
	if t.Begin != 0 || t.End != 0 || len(t.Keys) > maxKeys {
		return 0, errorf(CodeInvalidArgument, "invalid sparse target")
	}
	return len(t.Keys), nil
}

func (r *router) push(req PushRequest) (Ack, error) {
	m := r.snapshot()
	n, err := targetSize(req.Target)
	if err != nil {
		return Ack{}, err
	}
	if len(req.Values) != n*m.Width {
		return Ack{}, errorf(CodeInvalidArgument, "got %d values for %d keys of width %d", len(req.Values), n, m.Width)
	}
	parts := m.split(req.Target, req.Values, m.Width)
	if req.Iteration > 0 && req.Consistency.Mode != Eventual {
		parts = addTicks(m, parts)
		r.cuMu.Lock()
		if r.cuFrom == nil {
			r.cuFrom, r.cuSent = map[string]uint64{}, map[string]uint64{}
		}
		r.cuCons = req.Consistency
		for _, e := range m.Entries { // this push and every later one tick these servers
			if f := r.cuFrom[e.Addr]; f == 0 || req.Iteration < f {
				r.cuFrom[e.Addr] = req.Iteration
			}
		}
		r.cuMu.Unlock()
	}
	var applied atomic.Int32 // parts the server really applied (not duplicates)
	var clockMu sync.Mutex
	var clock VClock
	var dropped atomic.Int64
	var newest uint64 // highest map version any server reported
	retries, err := r.do(m, parts, m.Width, true, req.Iteration > 0 && req.Consistency.Mode != Eventual, func(p *part) error {
		var a Ack
		sub := PushRequest{Target: p.target, Values: p.values, Task: TaskID{Worker: r.worker, Seq: p.seq},
			Iteration: req.Iteration, Consistency: req.Consistency}
		if r.threshold > 0 {
			f := filterPart(p.target, p.values, m.Width, r.threshold, r.keyCache)
			sub.Target, sub.Values, sub.KeepMask = f.target, f.values, f.mask
			dropped.Add(int64(f.dropped))
		}
		if r.precision != PrecisionF64 {
			sub.Precision, sub.Packed, sub.Values = r.precision, packValues(sub.Values, r.precision), nil
		}
		if err := r.sendPush(p.addr, sub, &a); err != nil {
			return err
		}
		if !a.Duplicate {
			applied.Add(1)
		}
		clockMu.Lock()
		clock = clock.Max(a.Clock)
		newest = max(newest, a.MapVersion)
		clockMu.Unlock()
		return nil
	})
	if err == nil && req.Iteration > 0 && req.Consistency.Mode != Eventual {
		r.cuMu.Lock()
		r.cuDone.add(req.Iteration)
		r.cuMu.Unlock()
		r.catchUp(newest)
	}
	return Ack{Duplicate: len(parts) > 0 && applied.Load() == 0, Retries: retries, Clock: clock,
		Dropped: int(dropped.Load())}, err
}

// catchUp (Part E3) refreshes the map if a server reported a newer version,
// then tells servers that joined meanwhile which iterations this worker has
// finished. Without it, a new server would wait for this worker in a barrier or
// a bounded pull although the worker had nothing to send it.
//
// A server S is ticked by every push from iteration cuFrom[S] on (those pushes
// were split with a map containing S), so it only needs to hear about earlier
// iterations: catch-up(min(done, cuFrom[S]-1)), where done is the highest t with
// every push up to t completed (including parts re-routed to S). A server no
// push has been split for yet gets catch-up(done). Pushes can complete out of
// order in bounded mode, which is why "done" must be contiguous.
func (r *router) catchUp(newest uint64) {
	if newest > r.snapshot().Version {
		deadline := time.Now().Add(2 * time.Second)
		for r.snapshot().Version < newest && time.Now().Before(deadline) {
			r.refresh(r.snapshot().Version)
			if r.snapshot().Version < newest {
				time.Sleep(5 * time.Millisecond) // the manager publishes right after the transfer
			}
		}
	}
	m := r.snapshot()
	type send struct {
		addr string
		iter uint64
	}
	var sends []send
	r.cuMu.Lock()
	done, cons := r.cuDone.low, r.cuCons
	if done > 0 && cons.Mode != Eventual {
		for _, e := range m.Entries {
			target := done
			if f := r.cuFrom[e.Addr]; f != 0 {
				target = min(done, f-1)
			}
			if target > r.cuSent[e.Addr] {
				r.cuSent[e.Addr] = target
				sends = append(sends, send{e.Addr, target})
			}
		}
	}
	r.cuMu.Unlock()
	for _, sd := range sends {
		var a Ack
		_ = r.call(sd.addr, "ParameterServer.Push", PushRequest{Task: TaskID{Worker: r.worker}, Iteration: sd.iter,
			Consistency: cons, CatchUp: true}, &a)
	}
}

func (r *router) pull(req PullRequest) (Values, error) {
	m := r.snapshot()
	n, err := targetSize(req.Target)
	if err != nil {
		return Values{}, err
	}
	out := Values{Width: m.Width, Data: make([]float64, n*m.Width)}
	if req.Target.Dense {
		out.Keys = make([]uint64, n)
		for i := range out.Keys {
			out.Keys[i] = req.Target.Begin + uint64(i)
		}
	} else {
		out.Keys = append([]uint64(nil), req.Target.Keys...)
	}
	parts := m.split(req.Target, nil, m.Width)
	var clockMu sync.Mutex
	var newest uint64
	out.Retries, err = r.do(m, parts, m.Width, false, false, func(p *part) error {
		var v Values
		sub := PullRequest{Target: p.target, Worker: r.worker, Iteration: req.Iteration, Consistency: req.Consistency,
			Precision: r.precision}
		if r.keyCache && !p.target.Dense && len(p.target.Keys) > 0 {
			sub.KeySig, sub.NoEcho = keySig(p.target.Keys), true // the client merges by position, not by echoed keys
		}
		if err := r.call(p.addr, "ParameterServer.Pull", sub, &v); err != nil {
			return err
		}
		if v.Precision != PrecisionF64 {
			data, err := unpackValues(v.Packed, v.Precision)
			if err != nil {
				return err
			}
			v.Data = data
		}
		if v.Width != m.Width || len(v.Data) != p.n*m.Width {
			return errorf(CodeUnknown, "server %s returned %d values of width %d for %d keys", p.addr, len(v.Data), v.Width, p.n)
		}
		p.mergeInto(out.Data, v.Data, m.Width) // parts write disjoint slices of out.Data
		clockMu.Lock()
		newest = max(newest, v.MapVersion)
		out.Clock = out.Clock.Max(v.Clock)
		if v.HasProgress && (!out.HasProgress || v.Progress < out.Progress) {
			out.Progress, out.HasProgress = v.Progress, true // the least-advanced server bounds staleness
		}
		clockMu.Unlock()
		return nil
	})
	if err != nil {
		return Values{}, err
	}
	if newest > m.Version || r.snapshot().Version > m.Version {
		r.catchUp(newest) // the map changed: tell new servers about the last push
	}
	return out, nil
}

// sendPush sends one push sub-request. With key caching, a sparse push first
// carries only its key-list signature; on KEY_CACHE_MISS nothing was applied,
// so the same task (same id) is resent with the full list.
func (r *router) sendPush(addr string, sub PushRequest, a *Ack) error {
	keys := sub.Target.Keys
	if r.keyCache && !sub.Target.Dense && len(keys) > 0 {
		sub.KeySig, sub.KeyCount, sub.Target.Keys = keySig(keys), uint32(len(keys)), nil
		err := r.call(addr, "ParameterServer.Push", sub, a)
		if CodeOf(err) != CodeKeyCacheMiss {
			return err
		}
		sub.Target.Keys = keys // keep KeySig so the server caches the list again
	}
	return r.call(addr, "ParameterServer.Push", sub, a)
}

func hasAddr(parts []*part, addr string) bool {
	for _, p := range parts {
		if p.addr == addr {
			return true
		}
	}
	return false
}

// addTicks adds an empty part for every server the push does not touch, so
// that every server learns the worker finished the iteration (Part C4).
func addTicks(m OwnershipMap, parts []*part) []*part {
	has := map[string]bool{}
	for _, p := range parts {
		has[p.addr] = true
	}
	for _, e := range m.Entries {
		if !has[e.Addr] {
			has[e.Addr] = true
			parts = append(parts, &part{addr: e.Addr})
		}
	}
	return parts
}

func (r *router) setUpdater(rule UpdateRule) error {
	r.mu.Lock()
	mgr := r.mgr
	r.mu.Unlock()
	if mgr == nil {
		if err := r.fetchMap(); err != nil {
			return err
		}
		r.mu.Lock()
		mgr = r.mgr
		r.mu.Unlock()
	}
	var ack Ack
	if err := mgr.Call("Manager.SetUpdater", rule, &ack); err != nil {
		return classify(err)
	}
	return nil
}

func (r *router) stats() (ClusterStats, error) {
	if err := r.fetchMap(); err != nil { // also (re)connects to the manager
		return ClusterStats{}, err
	}
	r.mu.Lock()
	mgr := r.mgr
	r.mu.Unlock()
	var st ClusterStats
	if err := mgr.Call("Manager.Stats", struct{}{}, &st); err != nil {
		return ClusterStats{}, classify(err)
	}
	return st, nil
}

func (r *router) bytes() (sent, received int64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, cc := range r.counters {
		sent += cc.sent.Load()
		received += cc.received.Load()
	}
	return sent, received
}

func (r *router) close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, sc := range r.conns {
		sc.rpc.Close()
	}
	r.conns = map[string]*serverConn{}
	if r.mgr != nil {
		r.mgr.Close()
		r.mgr = nil
	}
	return nil
}
