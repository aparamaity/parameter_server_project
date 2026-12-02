// Package paramserver implements the first, single-server coursework milestone.
package paramserver

import (
	"math"
	"sync"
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
}
type PullRequest struct {
	Target      Target
	Worker      uint32
	Iteration   uint64
	Consistency Consistency
}

// Ack acknowledges a push. Duplicate is true when the server had already
// applied a push with the same TaskID and therefore did nothing this time.
type Ack struct {
	Duplicate bool
}
type Values struct {
	Keys  []uint64
	Data  []float64
	Width int
}

// Store serializes pushes so concurrent read-modify-write operations cannot
// lose updates. Missing keys have an all-zero vector.
//
// Invariant: the duplicate check, the update and recording the TaskID happen
// under one write lock, so a push is applied at most once even if two copies
// of it arrive concurrently.
type Store struct {
	mu      sync.RWMutex
	weights map[uint64][]float64
	width   int
	rule    UpdateRule
	update  func(w, g float64) float64
	applied map[uint32]*seqSet // per worker: sequence numbers already applied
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
		applied: map[uint32]*seqSet{}}, nil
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
	keys, err := req.Target.expand()
	if err != nil {
		return err
	}
	if len(req.Values)%s.width != 0 || len(req.Values)/s.width != len(keys) {
		return errorf(CodeInvalidArgument, "got %d values for %d keys of width %d", len(req.Values), len(keys), s.width)
	}
	for _, v := range req.Values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return errorf(CodeInvalidArgument, "non-finite gradient")
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if req.Task.Seq != 0 {
		set := s.applied[req.Task.Worker]
		if set == nil {
			set = &seqSet{}
			s.applied[req.Task.Worker] = set
		}
		if set.has(req.Task.Seq) {
			reply.Duplicate = true // already applied: acknowledge without applying again
			return nil
		}
		set.add(req.Task.Seq)
	}
	for i, key := range keys {
		w := s.weights[key]
		if w == nil {
			w = make([]float64, s.width)
			s.weights[key] = w
		}
		for j := range w {
			w[j] = s.update(w[j], req.Values[i*s.width+j])
		}
	}
	return nil
}

// seqSet remembers which sequence numbers were applied, in O(gaps) memory:
// every number <= low is applied, plus the ones in above.
type seqSet struct {
	low   uint64
	above map[uint64]bool
}

func (s *seqSet) has(n uint64) bool { return n <= s.low || s.above[n] }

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

func (s *Store) Pull(req PullRequest, reply *Values) error {
	keys, err := req.Target.expand()
	if err != nil {
		return err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	reply.Keys = append([]uint64(nil), keys...)
	reply.Width = s.width
	reply.Data = make([]float64, len(keys)*s.width)
	for i, key := range keys {
		copy(reply.Data[i*s.width:(i+1)*s.width], s.weights[key])
	}
	return nil
}
