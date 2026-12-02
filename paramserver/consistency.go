package paramserver

import (
	"sort"
	"sync"
	"time"
)

// Consistency (brief 2.6, Part C4) is enforced on the server.
//
// Each server keeps a progress clock: for every active worker w, progress[w]
// is the highest iteration t such that all of w's pushes up to t have been
// applied here. A worker's push for iteration t reaches every server: the
// servers that own none of its keys receive an empty "tick", so they can tell
// "no keys here" from "not arrived yet".
//
//   - Eventual: pushes are applied on arrival; pulls never wait.
//   - Bounded(tau): pushes are applied on arrival; a pull for iteration t waits
//     until progress[w] >= t-tau-1 for every active worker (stale-synchronous
//     parallel). The data a pull returns therefore includes every worker's
//     updates up to t-tau-1: server-side staleness <= tau.
//   - Sequential (tau = 0): pushes for iteration t are buffered in a barrier.
//     When every active worker's push for t has arrived (and t-1 is applied),
//     their summed gradients are applied once and all of them are acknowledged.
//     A pull for t waits until t-1 is applied, so every worker reads exactly
//     w(t-1): the setting of the brief's correctness oracle.
//
// Lock order: consMu before s.mu, never the reverse. Waiting releases both.
//
// Membership comes from the manager (SetMembers). A worker that left no longer
// holds back barriers or pulls. Crash detection is not done here (Part F4).

// waitLimit bounds how long a pull or a buffered push may wait.
const waitLimit = 2 * time.Minute

// Members is the set of active workers sent by the manager; each maps to the
// first iteration the worker takes part in.
type Members struct {
	Version uint64
	Start   map[uint32]uint64
}

type barrier struct {
	arrived map[uint32]bool
	grads   map[uint64][]float64 // summed gradients per key
	touched []touch              // for the per-range clocks, applied with the data
	done    chan struct{}
}

type touch struct {
	worker uint32
	target Target
	keys   []uint64
}

type consState struct {
	mu       sync.Mutex // "consMu"
	cond     *sync.Cond
	version  uint64
	start    map[uint32]uint64 // active workers -> first iteration
	progress map[uint32]*seqSet
	pending  map[uint64]*barrier // sequential barriers by iteration
	caught   map[uint32]uint64   // Part E3: catch-up iterations not yet applied to progress (see catchUp)
}

func newConsState() *consState {
	c := &consState{start: map[uint32]uint64{}, progress: map[uint32]*seqSet{}, pending: map[uint64]*barrier{},
		caught: map[uint32]uint64{}}
	c.cond = sync.NewCond(&c.mu)
	return c
}

// SetMembers installs the manager's current worker set (RPC "ParameterServer.SetMembers").
func (s *Store) SetMembers(m Members, reply *Ack) error {
	c := s.cons
	c.mu.Lock()
	defer c.mu.Unlock()
	if m.Version <= c.version {
		return nil // stale or repeated
	}
	c.version = m.Version
	for w := range c.start {
		if _, ok := m.Start[w]; !ok {
			delete(c.start, w) // left: no longer awaited
			delete(c.progress, w)
		}
	}
	for w, st := range m.Start {
		if _, ok := c.start[w]; !ok {
			c.start[w] = st
			if c.progress[w] == nil {
				c.progress[w] = &seqSet{low: st - 1} // joins at iteration st
			}
		}
	}
	s.tryBarriersLocked()
	c.cond.Broadcast()
	return nil
}

// minProgressLocked is the iteration every active worker has completed here.
func (c *consState) minProgressLocked() (uint64, bool) {
	first, m := true, uint64(0)
	for w := range c.start {
		if p := c.progress[w].low; first || p < m {
			m, first = p, false
		}
	}
	return m, !first
}

// satisfiedLocked: every active worker that takes part in iteration need has completed it.
func (c *consState) satisfiedLocked(need uint64) bool {
	for w, st := range c.start {
		if st <= need && c.progress[w].low < need {
			return false
		}
	}
	return true
}

// waitForPull blocks a pull for iteration t until the bound of its mode holds.
func (s *Store) waitForPull(t uint64, cons Consistency) error {
	tau := uint64(0)
	switch cons.Mode {
	case Eventual:
		return nil
	case Bounded:
		tau = uint64(cons.Tau)
	}
	if t == 0 || t <= tau+1 {
		return nil // nothing to wait for yet
	}
	need := t - tau - 1
	c := s.cons
	c.mu.Lock()
	defer c.mu.Unlock()
	deadline := time.Now().Add(waitLimit)
	timer := time.AfterFunc(waitLimit, func() { c.mu.Lock(); c.cond.Broadcast(); c.mu.Unlock() })
	defer timer.Stop()
	for !c.satisfiedLocked(need) {
		if time.Now().After(deadline) {
			return errorf(CodeTimeout, "pull for iteration %d still waiting for every worker to finish iteration %d", t, need)
		}
		c.cond.Wait()
	}
	return nil
}

// completeLocked records that worker finished iteration t here.
func (c *consState) completeLocked(worker uint32, t uint64) {
	if p := c.progress[worker]; p != nil {
		p.add(t)
	}
}

// catchUp records that worker has finished every iteration up to t (Part E3):
// it counts as arrived in pending barriers up to t, and its progress is raised
// once those barriers have been applied (applyCatchUpsLocked).
// The client sends it only after its push for t completed everywhere, including
// any parts re-routed here, so all of its data for iterations <= t has already
// reached this server: it is safe to count it as arrived and progressed.
func (s *Store) catchUp(worker uint32, t uint64) {
	c := s.cons
	c.mu.Lock()
	defer c.mu.Unlock()
	if t > c.caught[worker] {
		c.caught[worker] = t
	}
	for it, b := range c.pending {
		if it <= t {
			b.arrived[worker] = true
		}
	}
	s.tryBarriersLocked() // also applies the catch-up to progress, as far as is safe
	c.cond.Broadcast()
}

// applyCatchUpsLocked raises each caught-up worker's progress, but never past
// an iteration whose barrier here is still unapplied: progress means "this
// worker's updates up to t are applied here", and a pull trusts it. The rest is
// applied as those barriers complete. Called with cons.mu held.
func (c *consState) applyCatchUpsLocked() {
	if len(c.caught) == 0 {
		return
	}
	lowest, any := uint64(0), false
	for it := range c.pending {
		if !any || it < lowest {
			lowest, any = it, true
		}
	}
	for w, t := range c.caught {
		limit := t
		if any && lowest <= t {
			limit = lowest - 1
		}
		if p := c.progress[w]; p != nil {
			p.raise(limit)
		}
		if limit == t {
			delete(c.caught, w)
		}
	}
}

// markApplied is called after an immediately-applied push (eventual/bounded).
func (s *Store) markApplied(worker uint32, t uint64) {
	c := s.cons
	c.mu.Lock()
	c.completeLocked(worker, t)
	s.tryBarriersLocked() // a late worker may complete an older barrier's precondition
	c.cond.Broadcast()
	c.mu.Unlock()
}

// arriveSequentialLocked adds a push to iteration t's barrier and returns a
// channel closed once that barrier has been applied. Called with cons.mu and
// s.mu held (the caller then runs tryBarriersLocked and waits).
func (s *Store) arriveSequentialLocked(req PushRequest, keys []uint64) <-chan struct{} {
	c := s.cons
	t, w := req.Iteration, req.Task.Worker
	st, member := c.start[w]
	if !member || len(c.start) == 0 || c.progress[w].has(t) || t < st {
		// Not part of a barrier (no membership, or this iteration is already
		// complete for w): apply immediately, like a bounded/eventual push.
		s.applyLocked(keys, req.Values)
		s.recordClockLocked(req.Target, keys, w, t)
		c.completeLocked(w, t)
		closed := make(chan struct{})
		close(closed)
		return closed
	}
	b := c.pending[t]
	if b == nil {
		b = &barrier{arrived: map[uint32]bool{}, grads: map[uint64][]float64{}, done: make(chan struct{})}
		c.pending[t] = b
	}
	b.arrived[w] = true
	for i, k := range keys {
		g := b.grads[k]
		if g == nil {
			g = make([]float64, s.width)
			b.grads[k] = g
		}
		for j := range g {
			g[j] += req.Values[i*s.width+j]
		}
	}
	b.touched = append(b.touched, touch{worker: w, target: req.Target, keys: keys})
	return b.done
}

// tryBarriersLocked applies every pending barrier that is complete, oldest
// first. A barrier for t is complete when every active worker taking part in
// t has arrived, and every active worker has completed t-1 here.
// Called with consMu held; takes s.mu (consMu -> s.mu order).
func (s *Store) tryBarriersLocked() {
	c := s.cons
	ts := make([]uint64, 0, len(c.pending))
	for t := range c.pending {
		ts = append(ts, t)
	}
	sort.Slice(ts, func(i, j int) bool { return ts[i] < ts[j] })
	defer c.applyCatchUpsLocked() // progress may advance as barriers complete
loop:
	for _, t := range ts {
		b := c.pending[t]
		if !c.satisfiedLocked(t - 1) {
			break
		}
		for w, st := range c.start {
			if st <= t && !b.arrived[w] && !c.progress[w].has(t) {
				break loop // still waiting for w's push of iteration t
			}
		}
		s.mu.Lock()
		for k, g := range b.grads {
			s.applyKeyLocked(k, g)
		}
		for _, tc := range b.touched {
			s.recordClockLocked(tc.target, tc.keys, tc.worker, t)
		}
		s.mu.Unlock()
		for w := range b.arrived {
			c.completeLocked(w, t)
		}
		delete(c.pending, t)
		close(b.done)
		c.cond.Broadcast()
	}
}

// --- data helpers (called with s.mu held for writing) ---

func (s *Store) applyLocked(keys []uint64, values []float64) {
	for i, k := range keys {
		s.applyKeyLocked(k, values[i*s.width:(i+1)*s.width])
	}
}

func (s *Store) applyKeyLocked(k uint64, g []float64) {
	for _, o := range s.outgoing { // Part E: record changes to a range being handed over
		if o.r.contains(k) {
			o.dirty[k] = true
		}
	}
	w := s.weights[k]
	if w == nil {
		w = make([]float64, s.width)
		s.weights[k] = w
	}
	for j := range w {
		w[j] = s.update(w[j], g[j])
	}
}

// recordClockLocked: C3, record (worker, iteration) on the pushed keys' clocks.
// Pushes without an iteration number carry no logical time.
func (s *Store) recordClockLocked(t Target, keys []uint64, worker uint32, iter uint64) {
	if iter == 0 {
		return
	}
	if t.Dense {
		s.clocks.update(Range{t.Begin, t.End}, worker, iter)
	} else {
		s.clocks.updateKeys(keys, worker, iter)
	}
}
