package harness

import (
	"reflect"
	"slices"
	"strings"
	"testing"
)

func sparseConfig() *Config {
	return &Config{
		Seed:        42,
		Cluster:     ClusterConfig{Servers: 1},
		Consistency: ConsistencyConfig{Mode: "eventual"},
		Model: ModelConfig{NumKeys: 1000, ValueWidth: 2, LearningRate: 0.1,
			Target: Dist{Dist: "normal", Std: 1}},
		Workers: WorkersConfig{Count: 4, Iterations: 3,
			ComputeMs:  Dist{Dist: "lognormal", Median: 20, Sigma: 0.4},
			Stragglers: Stragglers{Fraction: 0.25, Slowdown: 5}},
		Access:   AccessConfig{Mode: "sparse", KeysPerIter: 50, ZipfS: 1.1, Scatter: true},
		Gradient: GradientConfig{Type: "target_diff", NoiseStd: 0.1},
	}
}

// Same config and seed must reproduce key sets, compute times, target and gradients (brief 5.3 MUST).
func TestSameSeedReproducesWorkload(t *testing.T) {
	run := func() (keys [][]uint64, comp []int64, grads [][]float64, target []float64) {
		w := NewWorkload(sparseConfig())
		s := w.Stream(1)
		for it := 1; it <= 5; it++ {
			k := s.NextTarget().Keys
			keys = append(keys, k)
			comp = append(comp, int64(s.NextCompute()))
			grads = append(grads, s.Gradient(it, k, make([]float64, len(k)*2)))
		}
		return keys, comp, grads, w.Target
	}
	k1, c1, g1, t1 := run()
	k2, c2, g2, t2 := run()
	if !reflect.DeepEqual(k1, k2) || !reflect.DeepEqual(c1, c2) || !reflect.DeepEqual(g1, g2) || !reflect.DeepEqual(t1, t2) {
		t.Fatal("same seed produced a different workload")
	}
}

func TestDifferentSeedsAndWorkersDiffer(t *testing.T) {
	a := NewWorkload(sparseConfig())
	c := sparseConfig()
	c.Seed = 43
	b := NewWorkload(c)
	if reflect.DeepEqual(a.Target, b.Target) {
		t.Fatal("different seeds gave the same target")
	}
	if reflect.DeepEqual(a.Stream(0).NextTarget().Keys, a.Stream(1).NextTarget().Keys) {
		t.Fatal("two workers drew identical key sets")
	}
}

func TestSparseKeysSortedUniqueInRange(t *testing.T) {
	s := NewWorkload(sparseConfig()).Stream(0)
	for i := 0; i < 20; i++ {
		k := s.NextTarget().Keys
		if !slices.IsSorted(k) || len(slices.Compact(slices.Clone(k))) != len(k) {
			t.Fatalf("keys not sorted and unique: %v", k)
		}
		if len(k) == 0 || len(k) > 50 || k[len(k)-1] >= 1000 {
			t.Fatalf("bad key set size or range: %d keys, max %d", len(k), k[len(k)-1])
		}
	}
}

// Without scatter, rank 1 is key 0, so key 0 must be by far the most popular (Zipf skew).
func TestZipfSkewWithoutScatter(t *testing.T) {
	c := sparseConfig()
	c.Access.Scatter = false
	c.Access.KeysPerIter = 1
	s := NewWorkload(c).Stream(0)
	counts := map[uint64]int{}
	for i := 0; i < 20000; i++ {
		counts[s.NextTarget().Keys[0]]++
	}
	if !(counts[0] > counts[1] && counts[1] > counts[10] && counts[10] > counts[500]) {
		t.Fatalf("no Zipf skew: c0=%d c1=%d c10=%d c500=%d", counts[0], counts[1], counts[10], counts[500])
	}
}

// With scatter, the hottest key is a fixed seeded permutation of rank 1, usually not key 0.
func TestScatterIsSeededPermutation(t *testing.T) {
	w := NewWorkload(sparseConfig())
	seen := make([]bool, len(w.perm))
	for _, k := range w.perm {
		if seen[k] {
			t.Fatal("perm is not a permutation")
		}
		seen[k] = true
	}
	if reflect.DeepEqual(w.perm[:10], []uint64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
		t.Fatal("perm looks like the identity")
	}
}

func TestDenseRangeWithinBounds(t *testing.T) {
	c := sparseConfig()
	c.Access = AccessConfig{Mode: "dense", RangeSize: 100}
	s := NewWorkload(c).Stream(0)
	for i := 0; i < 100; i++ {
		tg := s.NextTarget()
		if !tg.Dense || tg.End-tg.Begin != 100 || tg.End > 1000 {
			t.Fatalf("bad dense target %+v", tg)
		}
	}
	c.Access.RangeSize = 1000 // the whole key space: always [0, 1000)
	if tg := NewWorkload(c).Stream(0).NextTarget(); tg.Begin != 0 || tg.End != 1000 {
		t.Fatalf("full-range target = %+v", tg)
	}
}

func TestStragglersAndTargetDiffGradient(t *testing.T) {
	w := NewWorkload(sparseConfig()) // 4 workers, fraction 0.25: exactly worker 0 straggles
	if !w.Stream(0).Straggler || w.Stream(1).Straggler {
		t.Fatal("expected only worker 0 to be a straggler")
	}
	c := sparseConfig()
	c.Gradient.NoiseStd = 0
	w = NewWorkload(c)
	keys := []uint64{3, 7}
	pulled := []float64{1, 2, 3, 4}
	g := w.Stream(0).Gradient(1, keys, pulled)
	want := []float64{1 - w.Target[6], 2 - w.Target[7], 3 - w.Target[14], 4 - w.Target[15]}
	if !reflect.DeepEqual(g, want) {
		t.Fatalf("g = %v, want %v", g, want)
	}
}

func TestFixedGradientIsPure(t *testing.T) {
	if FixedGradient(2, 5, 99, 0) != FixedGradient(2, 5, 99, 0) {
		t.Fatal("not deterministic")
	}
	v := FixedGradient(1, 2, 3, 0) * 1024
	if v != float64(int(v)) || v < 1 || v > 16 {
		t.Fatalf("fixed gradient %v is not a multiple of 1/1024 in [1,16]/1024", v/1024)
	}
}

func TestConfigValidationAndExampleFile(t *testing.T) {
	if _, err := LoadConfig("../configs/x1_sequential_dense.json"); err != nil {
		t.Fatal(err)
	}
	bad := sparseConfig()
	bad.Access.ZipfS = 1.0
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "zipf_s") {
		t.Fatalf("zipf_s = 1 should be rejected, got %v", err)
	}
	bad = sparseConfig()
	bad.Consistency = ConsistencyConfig{Mode: "bounded", Tau: 0}
	if err := bad.Validate(); err == nil {
		t.Fatal("bounded with tau 0 should be rejected")
	}
}
