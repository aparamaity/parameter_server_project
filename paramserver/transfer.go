package paramserver

import (
	"net/rpc"
)

// Two-phase range transfer (Part E1, brief Figure 7).
//
//	new owner                              old owner
//	Fetch(R, from) --TransferBegin(R)-->   snapshot of R; start recording which
//	                                        keys of R change; KEEP SERVING R
//	               <--snapshot---------
//	               --TransferFinish(R)->   under the data lock: current values of
//	                                        the changed keys + R's clocks; stop
//	                                        owning R (later requests: NOT_OWNER)
//	               <--changes----------
//	install snapshot, then changes, then clocks; own R
//
// Why nothing is lost: every push to R is applied by the old owner either
// before the snapshot (it is in the snapshot), or between snapshot and finish
// (its keys are recorded, and their current values are sent in phase 2), or it
// arrives after finish and is rejected with NOT_OWNER without being applied, so
// the client re-routes it. Updates are sums, so a changed key's current value
// already includes every push applied to it in between: no push log is needed.
//
// Not moved: task-id records (a retried push whose first reply was lost could
// be applied again by the new owner: a lost-reply fault, Part F) and key caches
// (a miss simply resends the keys).

// TransferArgs names the range being moved. NewVersion is the map version the
// manager will publish afterwards: at TransferFinish the old owner adopts it at
// once, so a client that still uses the old map learns from the very next
// reply that its map is stale (Part E3).
type TransferArgs struct {
	Range      Range
	NewVersion uint64
}

// SeqState is a progress record (a seqSet) on the wire.
type SeqState struct {
	Low   uint64
	Above []uint64
}

// PendingWork is a sequential barrier's work for the moved keys (Part E3).
type PendingWork struct {
	Iter    uint64
	Arrived []uint32 // workers whose iteration-Iter push already reached the old owner
	Keys    []uint64 // moved keys with buffered gradients
	Grads   []float64
	Touched []TouchWire // per worker, the moved keys it pushed (for the clocks)
}

// TouchWire records which moved keys a worker pushed in a pending iteration.
type TouchWire struct {
	Worker uint32
	Keys   []uint64
}

// TransferData carries a snapshot (phase 1) or the changes (phase 2).
type TransferData struct {
	Range   Range
	Width   int
	Keys    []uint64
	Data    []float64      // key-major, Width values per key
	Clocks  []ClockSegment // phase 2 only: R's per-range vector clocks
	Changed int            // phase 2 only: keys changed since the snapshot
	// Phase 2 only (Part E3): the progress clock and pending barrier work.
	Progress map[uint32]SeqState
	Pending  []PendingWork
}

// FetchArgs asks a server to take over Range from the server at From.
//
// Inherit (a join) also takes over the old owner's progress clock and, for
// pending barriers, the set of workers that already arrived: those workers do
// not know the new server yet and will send it nothing for those iterations.
// A removal must not inherit them: the receiving neighbour is in every
// worker's map, so the workers still send it their own pushes, and counting
// them as arrived early would let a barrier complete before their data comes.
type FetchArgs struct {
	Range      Range
	From       string
	NewVersion uint64
	Inherit    bool
}

// FetchReply reports what moved.
type FetchReply struct {
	SnapshotKeys int
	ChangedKeys  int
}

// outgoing tracks a range being handed over: which of its keys changed since
// the snapshot.
type outgoing struct {
	r     Range
	dirty map[uint64]bool
}

// fetchPause is a test hook run between the two phases (nil otherwise).
var fetchPause func()

// TransferBegin is phase 1 on the old owner (RPC "ParameterServer.TransferBegin").
func (s *Store) TransferBegin(a TransferArgs, reply *TransferData) error {
	r := a.Range
	if r.Begin >= r.End {
		return errorf(CodeInvalidArgument, "empty transfer range [%d, %d)", r.Begin, r.End)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.managed {
		return errorf(CodeInvalidArgument, "a standalone server has no ranges to transfer")
	}
	if err := s.checkOwned(Target{Dense: true, Begin: r.Begin, End: r.End}, nil); err != nil {
		return err
	}
	for _, o := range s.outgoing {
		if o.r.Begin < r.End && r.Begin < o.r.End {
			return errorf(CodeInvalidArgument, "a transfer of an overlapping range is already in progress")
		}
	}
	s.outgoing = append(s.outgoing, &outgoing{r: r, dirty: map[uint64]bool{}})
	reply.Range, reply.Width = r, s.width
	for k, w := range s.weights {
		if r.contains(k) {
			reply.Keys = append(reply.Keys, k)
			reply.Data = append(reply.Data, w...)
		}
	}
	return nil
}

// TransferFinish is phase 2 on the old owner (RPC "ParameterServer.TransferFinish").
// From here on the old owner rejects R with NOT_OWNER.
func (s *Store) TransferFinish(a TransferArgs, reply *TransferData) error {
	r := a.Range
	s.cons.mu.Lock() // lock order: consistency state, then data
	defer s.cons.mu.Unlock()
	s.mu.Lock()
	defer s.mu.Unlock()
	idx := -1
	for i, o := range s.outgoing {
		if o.r == r {
			idx = i
		}
	}
	if idx < 0 {
		return errorf(CodeInvalidArgument, "no transfer of [%d, %d) in progress", r.Begin, r.End)
	}
	o := s.outgoing[idx]
	reply.Range, reply.Width, reply.Changed = r, s.width, len(o.dirty)
	for k := range o.dirty {
		if w, ok := s.weights[k]; ok {
			reply.Keys = append(reply.Keys, k)
			reply.Data = append(reply.Data, w...)
		}
	}
	reply.Clocks = s.clocks.segmentsIn(r)
	reply.Progress, reply.Pending = s.handOverConsistencyLocked(r)
	if a.NewVersion > s.version {
		s.version = a.NewVersion // tell stale clients at once (Part E3)
	}
	// Relinquish R: from now on checkOwned rejects it.
	s.owned = subtractRange(s.owned, r)
	for k := range s.weights {
		if r.contains(k) {
			delete(s.weights, k)
		}
	}
	s.clocks.clear(r)
	s.outgoing = append(s.outgoing[:idx], s.outgoing[idx+1:]...)
	return nil
}

// Fetch runs both phases against the old owner and installs the range here
// (RPC "ParameterServer.Fetch", called by the manager on the new owner).
// Nothing is installed unless both phases succeed.
func (s *Store) Fetch(a FetchArgs, reply *FetchReply) error {
	s.mu.RLock()
	managed, width := s.managed, s.width
	s.mu.RUnlock()
	if !managed {
		return errorf(CodeInvalidArgument, "this server has not been assigned by a manager")
	}
	c, err := rpc.Dial("tcp", a.From)
	if err != nil {
		return classify(err)
	}
	defer c.Close()
	var snap, changes TransferData
	if err := c.Call("ParameterServer.TransferBegin", TransferArgs{Range: a.Range, NewVersion: a.NewVersion}, &snap); err != nil {
		return classify(err)
	}
	if snap.Width != width {
		return errorf(CodeInvalidArgument, "width %d here, %d at the old owner", width, snap.Width)
	}
	if fetchPause != nil {
		fetchPause()
	}
	if err := c.Call("ParameterServer.TransferFinish", TransferArgs{Range: a.Range, NewVersion: a.NewVersion}, &changes); err != nil {
		return classify(err)
	}
	s.cons.mu.Lock() // lock order: consistency state, then data
	defer s.cons.mu.Unlock()
	s.mu.Lock()
	for _, d := range []TransferData{snap, changes} { // the changes overwrite the snapshot
		for i, k := range d.Keys {
			s.weights[k] = append([]float64(nil), d.Data[i*width:(i+1)*width]...)
		}
	}
	for _, sg := range changes.Clocks {
		s.clocks.set(sg.Range, sg.Clock)
	}
	s.owned = mergeRanges(append(s.owned, a.Range))
	s.installConsistencyLocked(changes, a.Inherit, width)
	s.mu.Unlock()
	s.tryBarriersLocked() // takes s.mu itself
	s.cons.cond.Broadcast()
	reply.SnapshotKeys, reply.ChangedKeys = len(snap.Keys), changes.Changed
	return nil
}

// handOverConsistencyLocked extracts the progress clock and the pending
// barrier work for the moved range r. The moved gradients leave this server's
// barriers. Called with cons.mu and mu held.
func (s *Store) handOverConsistencyLocked(r Range) (map[uint32]SeqState, []PendingWork) {
	c := s.cons
	progress := map[uint32]SeqState{}
	for w, p := range c.progress {
		st := SeqState{Low: p.low}
		for k := range p.above {
			st.Above = append(st.Above, k)
		}
		progress[w] = st
	}
	var pending []PendingWork
	for t, b := range c.pending {
		pw := PendingWork{Iter: t}
		for w := range b.arrived {
			pw.Arrived = append(pw.Arrived, w)
		}
		for k, g := range b.grads {
			if r.contains(k) {
				pw.Keys = append(pw.Keys, k)
				pw.Grads = append(pw.Grads, g...)
				delete(b.grads, k)
			}
		}
		for _, tc := range b.touched {
			var keys []uint64
			if tc.target.Dense {
				for k := max(tc.target.Begin, r.Begin); k < min(tc.target.End, r.End); k++ {
					keys = append(keys, k)
				}
			} else {
				for _, k := range tc.keys {
					if r.contains(k) {
						keys = append(keys, k)
					}
				}
			}
			if len(keys) > 0 {
				pw.Touched = append(pw.Touched, TouchWire{Worker: tc.worker, Keys: keys})
			}
		}
		pending = append(pending, pw)
	}
	return progress, pending
}

// installConsistencyLocked merges handed-over consistency state (see FetchArgs
// for when arrivals and progress are inherited). Called with cons.mu and mu held.
func (s *Store) installConsistencyLocked(d TransferData, inherit bool, width int) {
	c := s.cons
	if inherit {
		for w, st := range d.Progress {
			p := c.progress[w]
			if p == nil {
				if _, member := c.start[w]; !member {
					continue // the worker has left
				}
				p = &seqSet{}
				c.progress[w] = p
			}
			p.raise(st.Low)
			for _, k := range st.Above {
				p.add(k)
			}
		}
	}
	for _, pw := range d.Pending {
		b := c.pending[pw.Iter]
		if b == nil {
			b = &barrier{arrived: map[uint32]bool{}, grads: map[uint64][]float64{}, done: make(chan struct{})}
			c.pending[pw.Iter] = b
		}
		for i, k := range pw.Keys {
			g := b.grads[k]
			if g == nil {
				g = make([]float64, width)
				b.grads[k] = g
			}
			for j := range g {
				g[j] += pw.Grads[i*width+j]
			}
		}
		for _, tw := range pw.Touched {
			b.touched = append(b.touched, touch{worker: tw.Worker, target: Target{Keys: tw.Keys}, keys: tw.Keys})
		}
		if inherit {
			for _, w := range pw.Arrived {
				b.arrived[w] = true
			}
		}
	}
}

// subtractRange removes r from a sorted, merged list of ranges.
func subtractRange(owned []Range, r Range) []Range {
	var out []Range
	for _, o := range owned {
		if o.End <= r.Begin || r.End <= o.Begin {
			out = append(out, o)
			continue
		}
		if o.Begin < r.Begin {
			out = append(out, Range{o.Begin, r.Begin})
		}
		if r.End < o.End {
			out = append(out, Range{r.End, o.End})
		}
	}
	return out
}
