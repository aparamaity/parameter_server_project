package harness

import (
	"math"
	"math/rand/v2"
	"slices"
	"time"

	"dscoursework/paramserver"
)

// Random-stream purposes. Each (worker, purpose) pair gets its own seeded
// generator, so a worker's key sets, compute times and noise never depend on
// timing or on how many values another stream has drawn.
const (
	streamKeys    = 1
	streamCompute = 2
	streamNoise   = 3
	streamTarget  = 4
	streamPerm    = 5
)

func newRand(seed uint64, worker int, purpose uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed, uint64(worker)<<8|purpose))
}

// Workload holds everything derived from the config and seed that is shared by
// all workers: the hidden target w* and the scatter permutation.
type Workload struct {
	cfg    *Config
	Target []float64 // w*, key-major: Target[key*width + j]
	perm   []uint64  // rank -> key when access.scatter is true
}

// NewWorkload builds w* and (if scatter is on) a fixed seeded permutation of the keys.
func NewWorkload(cfg *Config) *Workload {
	m := cfg.Model
	w := &Workload{cfg: cfg, Target: make([]float64, m.NumKeys*uint64(m.ValueWidth))}
	r := newRand(cfg.Seed, 0, streamTarget)
	for i := range w.Target {
		w.Target[i] = sample(m.Target, r)
	}
	if cfg.Access.Mode == "sparse" && cfg.Access.Scatter {
		w.perm = make([]uint64, m.NumKeys)
		for i := range w.perm {
			w.perm[i] = uint64(i)
		}
		pr := newRand(cfg.Seed, 0, streamPerm)
		pr.Shuffle(len(w.perm), func(i, j int) { w.perm[i], w.perm[j] = w.perm[j], w.perm[i] })
	}
	return w
}

// WorkerStream generates one worker's per-iteration inputs. Not safe for concurrent use;
// each worker owns one.
type WorkerStream struct {
	w         *Workload
	id        int
	keys      *rand.Rand
	compute   *rand.Rand
	noise     *rand.Rand
	zipf      *rand.Zipf
	Straggler bool
}

// Stream returns the generator for worker id (0-based). Workers 0..k-1 are the stragglers,
// where k = round(fraction * count): a deterministic, easy-to-explain choice.
func (w *Workload) Stream(id int) *WorkerStream {
	c := w.cfg
	s := &WorkerStream{
		w: w, id: id,
		keys:    newRand(c.Seed, id+1, streamKeys),
		compute: newRand(c.Seed, id+1, streamCompute),
		noise:   newRand(c.Seed, id+1, streamNoise),
	}
	if c.Access.Mode == "sparse" {
		// rand.Zipf draws k in [0, imax] with P(k) proportional to (v + k)^(-s).
		// With v = 1 this is rank r = k + 1 with P(r) proportional to r^(-s), as in brief section 5.4.
		s.zipf = rand.NewZipf(s.keys, c.Access.ZipfS, 1, c.Model.NumKeys-1)
	}
	nStrag := int(math.Round(c.Workers.Stragglers.Fraction * float64(c.Workers.Count)))
	s.Straggler = id < nStrag
	return s
}

// NextTarget returns the keys for the next iteration: in sparse mode a sorted,
// de-duplicated set from keys_per_iter Zipf draws; in dense mode a random
// contiguous range of range_size keys.
func (s *WorkerStream) NextTarget() paramserver.Target {
	a, n := s.w.cfg.Access, s.w.cfg.Model.NumKeys
	if a.Mode == "dense" {
		begin := uint64(0)
		if span := n - a.RangeSize; span > 0 {
			begin = s.keys.Uint64N(span + 1)
		}
		return paramserver.Target{Dense: true, Begin: begin, End: begin + a.RangeSize}
	}
	keys := make([]uint64, 0, a.KeysPerIter)
	for i := 0; i < a.KeysPerIter; i++ {
		rank := s.zipf.Uint64() // 0 = hottest
		if s.w.perm != nil {
			rank = s.w.perm[rank]
		}
		keys = append(keys, rank)
	}
	slices.Sort(keys)
	return paramserver.Target{Keys: slices.Compact(keys)}
}

// NextCompute returns this iteration's simulated compute time, including the straggler slowdown.
func (s *WorkerStream) NextCompute() time.Duration {
	ms := sample(s.w.cfg.Workers.ComputeMs, s.compute)
	if s.Straggler {
		ms *= s.w.cfg.Workers.Stragglers.Slowdown
	}
	if ms < 0 {
		ms = 0
	}
	return time.Duration(ms * float64(time.Millisecond))
}

// Gradient computes what the worker pushes for iteration t, given the weights it pulled.
//   - target_diff: g = W - w*[K] + N(0, noise_std)   (brief section 5.5)
//   - fixed:       g depends only on (worker, t, key, j), so the final weights are
//     independent of timing and can be computed offline (see FixedGradient).
func (s *WorkerStream) Gradient(t int, keys []uint64, pulled []float64) []float64 {
	width := s.w.cfg.Model.ValueWidth
	g := make([]float64, len(keys)*width)
	switch s.w.cfg.Gradient.Type {
	case "fixed":
		for i, k := range keys {
			for j := 0; j < width; j++ {
				g[i*width+j] = FixedGradient(s.id, t, k, j)
			}
		}
	default: // target_diff
		std := s.w.cfg.Gradient.NoiseStd
		for i, k := range keys {
			for j := 0; j < width; j++ {
				g[i*width+j] = pulled[i*width+j] - s.w.Target[k*uint64(width)+uint64(j)]
				if std > 0 {
					g[i*width+j] += std * s.noise.NormFloat64()
				}
			}
		}
	}
	return g
}

// FixedGradient is a pure function of (worker, iteration, key, component). Values
// are small multiples of 1/1024. If the learning rate is also a power of two
// (e.g. 0.0078125 = 2^-7), every product lr*g and every partial sum is exactly
// representable, so the final weights are bit-identical whatever order the
// server applies pushes in. With other rates, compare with a small tolerance.
func FixedGradient(worker, t int, key uint64, j int) float64 {
	h := uint64(worker)*7919 + uint64(t)*104729 + key*31 + uint64(j)*17
	return float64(h%16+1) / 1024
}

// ExpandKeys lists the keys a target addresses (a dense range becomes [Begin, End)).
func ExpandKeys(t paramserver.Target) []uint64 {
	if !t.Dense {
		return t.Keys
	}
	keys := make([]uint64, 0, t.End-t.Begin)
	for k := t.Begin; k < t.End; k++ {
		keys = append(keys, k)
	}
	return keys
}

func sample(d Dist, r *rand.Rand) float64 {
	switch d.Dist {
	case "normal":
		return d.Mean + d.Std*r.NormFloat64()
	case "lognormal":
		return d.Median * math.Exp(d.Sigma*r.NormFloat64())
	default: // "const" or unset
		return d.Mean
	}
}
