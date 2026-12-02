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

// TransferArgs names the range being moved.
type TransferArgs struct{ Range Range }

// TransferData carries a snapshot (phase 1) or the changes (phase 2).
type TransferData struct {
	Range   Range
	Width   int
	Keys    []uint64
	Data    []float64      // key-major, Width values per key
	Clocks  []ClockSegment // phase 2 only: R's per-range vector clocks
	Changed int            // phase 2 only: keys changed since the snapshot
}

// FetchArgs asks a (new) owner to take over Range from the server at From.
type FetchArgs struct {
	Range Range
	From  string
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
	if err := c.Call("ParameterServer.TransferBegin", TransferArgs{Range: a.Range}, &snap); err != nil {
		return classify(err)
	}
	if snap.Width != width {
		return errorf(CodeInvalidArgument, "width %d here, %d at the old owner", width, snap.Width)
	}
	if fetchPause != nil {
		fetchPause()
	}
	if err := c.Call("ParameterServer.TransferFinish", TransferArgs{Range: a.Range}, &changes); err != nil {
		return classify(err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, d := range []TransferData{snap, changes} { // the changes overwrite the snapshot
		for i, k := range d.Keys {
			s.weights[k] = append([]float64(nil), d.Data[i*width:(i+1)*width]...)
		}
	}
	for _, sg := range changes.Clocks {
		s.clocks.set(sg.Range, sg.Clock)
	}
	s.owned = mergeRanges(append(s.owned, a.Range))
	reply.SnapshotKeys, reply.ChangedKeys = len(snap.Keys), changes.Changed
	return nil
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
