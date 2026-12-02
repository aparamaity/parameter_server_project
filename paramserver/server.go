// Package paramserver implements the first, single-server coursework milestone.
package paramserver

import (
	"math"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

const maxKeys = 1_000_000

// Target selects either explicit keys or the half-open interval [Begin, End).
// Set Dense to true for a range; an empty sparse list or range is valid.
type Target struct {
	Keys       []uint64
	Dense      bool
	Begin, End uint64
}

func (t Target) expand() ([]uint64, error) {
	if t.Dense {
		if len(t.Keys) != 0 || t.End < t.Begin || t.End-t.Begin > maxKeys {
			return nil, errorf(CodeInvalidArgument, "invalid or oversized range")
		}
		keys := make([]uint64, int(t.End-t.Begin))
		for i := range keys {
			keys[i] = t.Begin + uint64(i)
		}
		return keys, nil
	}
	if t.Begin != 0 || t.End != 0 || len(t.Keys) > maxKeys {
		return nil, errorf(CodeInvalidArgument, "invalid sparse target")
	}
	seen := make(map[uint64]bool, len(t.Keys))
	for _, k := range t.Keys {
		if seen[k] {
			return nil, errorf(CodeInvalidArgument, "duplicate key %d", k)
		}
		seen[k] = true
	}
	return t.Keys, nil
}

type PushRequest struct {
	Target      Target
	Values      []float64
	Task        TaskID // (worker, seq); Seq 0 = not deduplicated
	Iteration   uint64
	Consistency Consistency
	// Part D key caching: when KeySig != 0 and Target.Keys is empty, the server
	// takes the KeyCount keys from its cache for this worker.
	KeySig   uint64
	KeyCount uint32
	// Part D reduced precision: when Precision != PrecisionF64, the values are
	// in Packed and Values is empty.
	Precision Precision
	Packed    []byte
	// Part D threshold filter with key caching: bit i set = the i-th key of the
	// (cached or sent) key list is pushed; Values hold only the kept keys.
	KeepMask []byte
	// CatchUp (Part E3): carries no data; it tells this server that the worker
	// has finished every iteration up to Iteration (sent by a client that
	// discovers a server it did not contact, after its push completed).
	CatchUp bool
}
type PullRequest struct {
	Target      Target
	Worker      uint32
	Iteration   uint64
	Consistency Consistency
	KeySig      uint64    // Part D: cache Target.Keys under this signature for later pushes
	NoEcho      bool      // Part D: the client already has the keys; do not send them back
	Precision   Precision // Part D: encoding of the reply's values
}

// Ack acknowledges a push. Duplicate is true when the server had already
// applied a push with the same TaskID and therefore did nothing this time.
type Ack struct {
	MapVersion uint64 // the ownership-map version this server knows (Part E3): a newer one means "refresh"
	Dropped    int    // filled in by a routed client: keys not sent by the threshold filter (Part D)
	Duplicate  bool
	Retries    int    // filled in by a routed client: deepest retry of any part after NOT_OWNER/UNAVAILABLE
	Clock      VClock // max clock over the pushed keys after this push (brief 5.2: Ack{clock})
}
type Values struct {
	Keys    []uint64
	Data    []float64
	Width   int
	Retries int    // filled in by a routed client
	Clock   VClock // max clock over the pulled keys: the freshest update each worker contributed
	// Progress is the iteration every active worker has completed on the
	// server(s) that answered (the minimum of the progress clock; Part C4).
	// HasProgress is false when no worker set is known (standalone use).
	Progress    uint64
	HasProgress bool
	// Part D: with a packed precision, the values are in Packed and Data is empty.
	Precision Precision
	Packed    []byte
	// MapVersion is the ownership-map version this server knows (Part E3).
	MapVersion uint64
}

// Store serializes pushes so concurrent read-modify-write operations cannot
// lose updates. Missing keys have an all-zero vector.
//
// Invariant: the duplicate check, the update and recording the TaskID happen
// under one write lock, so a push is applied at most once even if two copies
// of it arrive concurrently.
//
// Invariant (Part C): ownership is checked under the same lock as the update,
// so a request rejected with NOT_OWNER has changed nothing and is safe to
// re-route. A store that has never been assigned ranges (standalone mode, no
// manager) owns every key.
type Store struct {
	mu      sync.RWMutex
	weights map[uint64][]float64
	width   int
	rule    UpdateRule
	update  func(w, g float64) float64
	applied map[uint32]*seqSet // per worker: sequence numbers already applied
	managed bool               // true once a manager has assigned ranges
	owned   []Range            // sorted, merged; meaningful only when managed
	version uint64             // ownership map version of the last assignment
	clocks  *rangeClocks       // per-range vector clocks (Part C3)
	cons    *consState         // progress clock, barriers, membership (Part C4); see consistency.go

	outgoing []*outgoing // ranges being handed over (Part E); guarded by mu

	kcMu      sync.Mutex           // guards keyCaches (Part D); taken alone, never with other locks
	keyCaches map[uint32]*keyCache // per worker
	kcHits    atomic.Int64
	kcMisses  atomic.Int64
}

// resolveKeys replaces a push's signature by the cached key list (Part D).
// A miss is reported as KEY_CACHE_MISS before anything is applied, so the
// client can safely resend the same task with the full list.
func (s *Store) resolveKeys(req *PushRequest) error {
	if req.KeySig == 0 || req.Target.Dense || len(req.Target.Keys) != 0 || req.KeyCount == 0 {
		return nil
	}
	s.kcMu.Lock()
	defer s.kcMu.Unlock()
	keys, ok := s.keyCaches[req.Task.Worker].get(req.KeySig, req.KeyCount)
	if !ok {
		s.kcMisses.Add(1)
		return errorf(CodeKeyCacheMiss, "key list %x (%d keys) not cached for worker %d", req.KeySig, req.KeyCount, req.Task.Worker)
	}
	s.kcHits.Add(1)
	req.Target.Keys = keys
	return nil
}

// cacheKeys remembers a key list sent with a signature (Part D).
func (s *Store) cacheKeys(worker uint32, sig uint64, keys []uint64) {
	if sig == 0 || len(keys) == 0 {
		return
	}
	s.kcMu.Lock()
	defer s.kcMu.Unlock()
	c := s.keyCaches[worker]
	if c == nil {
		c = &keyCache{}
		s.keyCaches[worker] = c
	}
	c.put(sig, keys)
}

// Assignment is sent by the manager: the ranges this server owns from now on.
type Assignment struct {
	Version uint64
	Ranges  []Range
	Width   int
	Rule    UpdateRule
}

// Assign installs a new ownership assignment (RPC "ParameterServer.Assign").
// Older versions than the current one are ignored, so a delayed message from
// the manager can never roll ownership back.
func (s *Store) Assign(a Assignment, reply *Ack) error {
	update, err := a.Rule.compile()
	if err != nil {
		return err
	}
	if a.Width < 1 {
		return errorf(CodeInvalidArgument, "width must be >= 1, got %d", a.Width)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.managed && a.Version <= s.version {
		return nil // stale or repeated assignment
	}
	if a.Width != s.width {
		if len(s.weights) > 0 {
			return errorf(CodeInvalidArgument, "cannot change width from %d to %d: store not empty", s.width, a.Width)
		}
		s.width = a.Width
	}
	s.rule, s.update = a.Rule, update
	s.owned = mergeRanges(a.Ranges)
	s.version, s.managed = a.Version, true
	return nil
}

// checkOwned must be called with s.mu held.
func (s *Store) checkOwned(t Target, keys []uint64) error {
	if !s.managed {
		return nil
	}
	if t.Dense {
		if t.Begin == t.End {
			return nil
		}
		for _, r := range s.owned {
			if r.Begin <= t.Begin && t.End <= r.End {
				return nil
			}
		}
		return errorf(CodeNotOwner, "range [%d, %d) not owned by this server (map version %d)", t.Begin, t.End, s.version)
	}
	for _, k := range keys {
		i := sort.Search(len(s.owned), func(i int) bool { return s.owned[i].End > k })
		if i == len(s.owned) || !s.owned[i].contains(k) {
			return errorf(CodeNotOwner, "key %d not owned by this server (map version %d)", k, s.version)
		}
	}
	return nil
}

// mergeRanges sorts ranges and joins adjacent or overlapping ones.
func mergeRanges(rs []Range) []Range {
	out := append([]Range(nil), rs...)
	sort.Slice(out, func(i, j int) bool { return out[i].Begin < out[j].Begin })
	merged := out[:0]
	for _, r := range out {
		if r.Begin >= r.End {
			continue
		}
		if n := len(merged); n > 0 && r.Begin <= merged[n-1].End {
			merged[n-1].End = max(merged[n-1].End, r.End)
			continue
		}
		merged = append(merged, r)
	}
	return merged
}

func NewStore(width int, learningRate float64) (*Store, error) {
	if width < 1 {
		return nil, errorf(CodeInvalidArgument, "width must be >= 1, got %d", width)
	}
	rule := SGD(learningRate)
	update, err := rule.compile()
	if err != nil {
		return nil, err
	}
	return &Store{weights: make(map[uint64][]float64), width: width, rule: rule, update: update,
		applied: map[uint32]*seqSet{}, clocks: newRangeClocks(), cons: newConsState(),
		keyCaches: map[uint32]*keyCache{}}, nil
}

// SetUpdater replaces the update rule for all later pushes (RPC "ParameterServer.SetUpdater").
func (s *Store) SetUpdater(rule UpdateRule, reply *Ack) error {
	update, err := rule.compile()
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.rule, s.update = rule, update
	return nil
}

func (s *Store) Push(req PushRequest, reply *Ack) error {
	defer func() { reply.MapVersion = s.mapVersion() }()
	if req.CatchUp { // Part E3: progress information only
		s.catchUp(req.Task.Worker, req.Iteration)
		return nil
	}
	if err := s.resolveKeys(&req); err != nil {
		return err
	}
	if !req.Target.Dense {
		// Cache the FULL list under its signature, before any keep-mask selects
		// a subset: caching the subset would corrupt later pushes.
		s.cacheKeys(req.Task.Worker, req.KeySig, req.Target.Keys)
	}
	if len(req.KeepMask) > 0 { // Part D filter: keep only the masked keys
		if req.Target.Dense {
			return errorf(CodeInvalidArgument, "a keep-mask needs a sparse key list")
		}
		kept, err := applyMask(req.Target.Keys, req.KeepMask)
		if err != nil {
			return err
		}
		req.Target.Keys = kept
	}
	if req.Precision != PrecisionF64 { // Part D: decode, then validate exactly as before
		vals, err := unpackValues(req.Packed, req.Precision)
		if err != nil {
			return err
		}
		req.Values, req.Packed = vals, nil
	}
	keys, err := req.Target.expand()
	if err != nil {
		return err
	}
	for _, v := range req.Values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return errorf(CodeInvalidArgument, "non-finite gradient")
		}
	}
	// Sequential pushes hold the consistency lock from the ownership check to the
	// barrier insertion (lock order: consistency state, then data), so a range
	// transfer cannot run in between and leave this push's gradients behind on
	// a server that no longer owns the keys (Part E3).
	sequential := req.Consistency.Mode == Sequential && req.Iteration > 0
	if sequential {
		s.cons.mu.Lock()
	}
	unlock := func() {
		s.mu.Unlock()
		if sequential {
			s.cons.mu.Unlock()
		}
	}
	s.mu.Lock()
	if len(req.Values)%s.width != 0 || len(req.Values)/s.width != len(keys) {
		unlock()
		return errorf(CodeInvalidArgument, "got %d values for %d keys of width %d", len(req.Values), len(keys), s.width)
	}
	if err := s.checkOwned(req.Target, keys); err != nil {
		unlock()
		return err // rejected before anything is applied or recorded
	}
	if req.Task.Seq != 0 {
		set := s.applied[req.Task.Worker]
		if set == nil {
			set = &seqSet{}
			s.applied[req.Task.Worker] = set
		}
		if set.has(req.Task.Seq) {
			reply.Duplicate = true // already applied: acknowledge without applying again
			reply.Clock = s.clocks.maxOver(req.Target, keys)
			unlock()
			return nil
		}
		set.add(req.Task.Seq)
	}
	if sequential {
		// C4: buffer in iteration t's barrier; acknowledge once it is applied.
		done := s.arriveSequentialLocked(req, keys)
		s.mu.Unlock()
		s.tryBarriersLocked() // takes s.mu itself
		s.cons.cond.Broadcast()
		s.cons.mu.Unlock()
		select {
		case <-done:
		case <-time.After(waitLimit):
			return errorf(CodeTimeout, "iteration %d barrier not complete after %v (the push stays buffered)", req.Iteration, waitLimit)
		}
		s.mu.RLock()
		reply.Clock = s.clocks.maxOver(req.Target, keys)
		s.mu.RUnlock()
		return nil
	}
	s.applyLocked(keys, req.Values)
	s.recordClockLocked(req.Target, keys, req.Task.Worker, req.Iteration) // C3
	reply.Clock = s.clocks.maxOver(req.Target, keys)
	s.mu.Unlock()
	if req.Iteration > 0 {
		s.markApplied(req.Task.Worker, req.Iteration) // C4: advance the progress clock
	}
	return nil
}

// ServerStats describes one server's state (RPC "ParameterServer.Stats").
type ServerStats struct {
	Version        uint64
	Owned          []Range
	Keys           int // keys stored
	Clocks         int // logical per-range vector clocks over the owned ranges
	ClockSegments  int // physical segments stored (block storage)
	KeyCacheHits   int64
	KeyCacheMisses int64
}

func (s *Store) Stats(_ struct{}, reply *ServerStats) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	owned := s.owned
	if !s.managed {
		owned = []Range{{0, math.MaxUint64}}
	}
	reply.Version, reply.Owned, reply.Keys = s.version, append([]Range(nil), owned...), len(s.weights)
	reply.Clocks, reply.ClockSegments = s.clocks.count(owned)
	reply.KeyCacheHits, reply.KeyCacheMisses = s.kcHits.Load(), s.kcMisses.Load()
	return nil
}

// seqSet remembers which sequence numbers were applied, in O(gaps) memory:
// every number <= low is applied, plus the ones in above.
type seqSet struct {
	low   uint64
	above map[uint64]bool
}

func (s *seqSet) has(n uint64) bool { return n <= s.low || s.above[n] }

// raise marks every number up to n as present.
func (s *seqSet) raise(n uint64) {
	if n <= s.low {
		return
	}
	s.low = n
	for k := range s.above {
		if k <= n {
			delete(s.above, k)
		}
	}
	for s.above[s.low+1] {
		delete(s.above, s.low+1)
		s.low++
	}
}

func (s *seqSet) add(n uint64) {
	if s.above == nil {
		s.above = map[uint64]bool{}
	}
	s.above[n] = true
	for s.above[s.low+1] {
		delete(s.above, s.low+1)
		s.low++
	}
}

// mapVersion is the ownership-map version this server knows.
func (s *Store) mapVersion() uint64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.version
}

func (s *Store) Pull(req PullRequest, reply *Values) error {
	defer func() { reply.MapVersion = s.mapVersion() }()
	keys, err := req.Target.expand()
	if err != nil {
		return err
	}
	if !req.Target.Dense {
		s.cacheKeys(req.Worker, req.KeySig, keys)
	}
	// C4: wait (holding no lock) until the consistency bound for this iteration holds.
	if req.Iteration > 0 {
		if err := s.waitForPull(req.Iteration, req.Consistency); err != nil {
			return err
		}
	}
	s.cons.mu.Lock() // read progress before taking s.mu (lock order consMu -> s.mu)
	reply.Progress, reply.HasProgress = s.cons.minProgressLocked()
	s.cons.mu.Unlock()
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.checkOwned(req.Target, keys); err != nil {
		return err
	}
	if !req.NoEcho {
		reply.Keys = append([]uint64(nil), keys...)
	}
	reply.Width = s.width
	reply.Data = make([]float64, len(keys)*s.width)
	for i, key := range keys {
		copy(reply.Data[i*s.width:(i+1)*s.width], s.weights[key])
	}
	reply.Clock = s.clocks.maxOver(req.Target, keys)
	if req.Precision != PrecisionF64 { // Part D: send the values packed
		reply.Precision, reply.Packed, reply.Data = req.Precision, packValues(reply.Data, req.Precision), nil
	}
	return nil
}
