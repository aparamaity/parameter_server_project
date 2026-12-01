// Package paramserver implements the first, single-server coursework milestone.
package paramserver

import (
    "errors"
    "math"
    "sync"
)

const maxKeys = 1_000_000

// Target selects either explicit keys or the half-open interval [Begin, End).
// Set Dense to true for a range; an empty sparse list or range is valid.
type Target struct {
    Keys []uint64
    Dense bool
    Begin, End uint64
}

func (t Target) expand() ([]uint64, error) {
    if t.Dense {
        if len(t.Keys) != 0 || t.End < t.Begin || t.End-t.Begin > maxKeys {
            return nil, errors.New("INVALID_ARGUMENT: invalid or oversized range")
        }
        keys := make([]uint64, int(t.End-t.Begin))
        for i := range keys { keys[i] = t.Begin + uint64(i) }
        return keys, nil
    }
    if t.Begin != 0 || t.End != 0 || len(t.Keys) > maxKeys {
        return nil, errors.New("INVALID_ARGUMENT: invalid sparse target")
    }
    seen := make(map[uint64]bool, len(t.Keys))
    for _, k := range t.Keys {
        if seen[k] { return nil, errors.New("INVALID_ARGUMENT: duplicate key") }
        seen[k] = true
    }
    return t.Keys, nil
}

type PushRequest struct { Target Target; Values []float64 }
type PullRequest struct { Target Target }
type Ack struct{}
type Values struct { Keys []uint64; Data []float64; Width int }

// Store serializes pushes so concurrent read-modify-write operations cannot
// lose updates. Missing keys have an all-zero vector.
type Store struct {
    mu sync.RWMutex
    weights map[uint64][]float64
    width int
    rate float64
}

func NewStore(width int, learningRate float64) (*Store, error) {
    if width < 1 || math.IsNaN(learningRate) || math.IsInf(learningRate, 0) || learningRate <= 0 {
        return nil, errors.New("INVALID_ARGUMENT: width and finite learning rate must be positive")
    }
    return &Store{weights: make(map[uint64][]float64), width: width, rate: learningRate}, nil
}

func (s *Store) Push(req PushRequest, reply *Ack) error {
    keys, err := req.Target.expand()
    if err != nil { return err }
    if len(req.Values)%s.width != 0 || len(req.Values)/s.width != len(keys) {
        return errors.New("INVALID_ARGUMENT: values must contain width numbers per key")
    }
    for _, v := range req.Values {
        if math.IsNaN(v) || math.IsInf(v, 0) { return errors.New("INVALID_ARGUMENT: non-finite gradient") }
    }
    s.mu.Lock()
    defer s.mu.Unlock()
    for i, key := range keys {
        w := s.weights[key]
        if w == nil { w = make([]float64, s.width); s.weights[key] = w }
        for j := range w { w[j] -= s.rate * req.Values[i*s.width+j] }
    }
    return nil
}

func (s *Store) Pull(req PullRequest, reply *Values) error {
    keys, err := req.Target.expand()
    if err != nil { return err }
    s.mu.RLock()
    defer s.mu.RUnlock()
    reply.Keys = append([]uint64(nil), keys...)
    reply.Width = s.width
    reply.Data = make([]float64, len(keys)*s.width)
    for i, key := range keys { copy(reply.Data[i*s.width:(i+1)*s.width], s.weights[key]) }
    return nil
}
