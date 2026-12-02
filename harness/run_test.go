package harness

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"dscoursework/paramserver"
)

// startCluster runs a manager and n servers inside the test process (real TCP,
// real routing) and returns the manager's address.
func startCluster(t *testing.T, servers int, numKeys uint64, width int, rate float64) string {
	t.Helper()
	lc, err := paramserver.StartLocalCluster(servers, numKeys, width, paramserver.SGD(rate))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lc.Close)
	return lc.ManagerAddr
}

func baseConfig(t *testing.T) *Config {
	return &Config{
		Experiment:  "test",
		Seed:        7,
		Cluster:     ClusterConfig{Servers: 1},
		Consistency: ConsistencyConfig{Mode: "sequential"},
		Model: ModelConfig{NumKeys: 300, ValueWidth: 2, LearningRate: 0.1,
			Target: Dist{Dist: "normal", Std: 1}},
		Workers:  WorkersConfig{Count: 1, Iterations: 25, ComputeMs: Dist{Dist: "const", Mean: 0}},
		Access:   AccessConfig{Mode: "dense", RangeSize: 300},
		Gradient: GradientConfig{Type: "target_diff"},
		Output:   OutputConfig{Dir: t.TempDir()},
	}
}

// X1 for one worker: every key is updated once per iteration, so the brief's
// formula ||w(t) - w*|| = |1 - eta*m|^t ||w(0) - w*|| must hold (m = 1).
func TestSingleWorkerMatchesOracle(t *testing.T) {
	cfg := baseConfig(t)
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	s, err := Run(context.Background(), cfg, startCluster(t, 1, 300, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	want := math.Pow(1-0.1, 25) * s.InitialDistance
	if rel := math.Abs(*s.FinalDistance-want) / want; rel > 1e-12 {
		t.Fatalf("final distance %.15g, oracle %.15g (relative error %.2g)", *s.FinalDistance, want, rel)
	}
}

// The same oracle check through routing: 4 servers each own a quarter of the keys.
func TestSingleWorkerMatchesOracleOnFourServers(t *testing.T) {
	cfg := baseConfig(t)
	s, err := Run(context.Background(), cfg, startCluster(t, 4, cfg.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	if s.OracleMaxRelError == nil || *s.OracleMaxRelError > 1e-12 {
		t.Fatalf("oracle max relative error %v on 4 servers", s.OracleMaxRelError)
	}
}

// Fixed gradients with a power-of-two learning rate make every partial sum exact,
// so the final model must be bit-identical to an offline replay, whatever order
// 4 concurrent workers' pushes arrive in. A lost or duplicated push would show.
func TestFixedGradientsExactlyOnce(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Consistency = ConsistencyConfig{Mode: "eventual"}
	cfg.Model.LearningRate = 1.0 / 128
	cfg.Workers.Count, cfg.Workers.Iterations = 4, 30
	cfg.Access = AccessConfig{Mode: "sparse", KeysPerIter: 40, ZipfS: 1.2, Scatter: true}
	cfg.Gradient = GradientConfig{Type: "fixed"}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	addr := startCluster(t, 3, cfg.Model.NumKeys, 2, cfg.Model.LearningRate) // 3 servers: pushes are split
	s, err := Run(context.Background(), cfg, addr, nil)
	if err != nil {
		t.Fatal(err)
	}
	if s.FixedExact == nil || !*s.FixedExact {
		t.Fatalf("summary: fixed_exact %v, max diff %v", s.FixedExact, s.FixedMaxAbsDiff)
	}
	// Cross-check the summary's verdict with an independent pull.
	want := FixedExpected(cfg)
	c, err := paramserver.Connect(addr, 77)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	got, err := c.Pull(paramserver.Target{Dense: true, End: cfg.Model.NumKeys}).Wait(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got.Data[i] != want[i] {
			t.Fatalf("index %d: server %v, offline %v", i, got.Data[i], want[i])
		}
	}
}

// The check must notice missing work: the replay expects one more iteration
// than the workers ran. It must also refuse runs it cannot judge.
func TestFixedCheckDetectsMissingWork(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Consistency = ConsistencyConfig{Mode: "eventual"}
	cfg.Model.LearningRate = 1.0 / 128
	cfg.Workers.Count, cfg.Workers.Iterations = 2, 10
	cfg.Gradient = GradientConfig{Type: "fixed"}
	addr := startCluster(t, 2, cfg.Model.NumKeys, 2, cfg.Model.LearningRate)
	if _, err := Run(context.Background(), cfg, addr, nil); err != nil {
		t.Fatal(err)
	}
	c, err := paramserver.Connect(addr, 77)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	got, err := pullModel(context.Background(), c, cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Workers.Iterations = 11 // the replay now expects work that never happened
	if d := maxAbsDiff(got, FixedExpected(cfg)); d == 0 {
		t.Fatal("the replay did not notice a missing iteration")
	}
	if fixedCheckApplies(&Config{Gradient: GradientConfig{Type: "fixed"}, Scenario: []EventConfig{{Action: "kill_server"}}}) {
		t.Fatal("a killed server loses data: the check must not apply")
	}
}

func TestMetricFilesWritten(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Workers.Count, cfg.Workers.Iterations = 3, 5
	cfg.Output.ObserverEveryMs = 1
	s, err := Run(context.Background(), cfg, startCluster(t, 1, 300, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	rows := func(name string) [][]string {
		f, err := os.Open(filepath.Join(cfg.Output.Dir, name))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		r, err := csv.NewReader(f).ReadAll()
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	ops := rows("ops.csv")
	if len(ops) != 1+2*3*5 || ops[0][0] != "ts_ns" || ops[0][9] != "retries" {
		t.Fatalf("ops.csv: %d rows, header %v", len(ops), ops[0])
	}
	if it := rows("iterations.csv"); len(it) != 1+3*5 || it[0][4] != "staleness" {
		t.Fatalf("iterations.csv: %d rows, header %v", len(it), it[0])
	}
	if conv := rows("convergence.csv"); len(conv) < 2 || conv[len(conv)-1][3] != "final" {
		t.Fatalf("convergence.csv has no final row: %v", conv)
	}
	rows("events.csv")
	raw, err := os.ReadFile(filepath.Join(cfg.Output.Dir, "summary.json"))
	if err != nil {
		t.Fatal(err)
	}
	var back Summary
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	if back.PushesCompleted != 15 || back.FailedOps != 0 || back.WireBytesSent <= 0 || s.Push.P99 < s.Push.P50 {
		t.Fatalf("unexpected summary: %+v", back)
	}
	// Dense full-range pushes on one server: one clock for [0, 300) plus the untouched tail.
	if back.ClockCount == nil || *back.ClockCount != 2 || len(back.ClocksPerServer) != 1 {
		t.Fatalf("clock count %v per server %v, want 2 on 1 server", back.ClockCount, back.ClocksPerServer)
	}
	if clk := rows("clocks.csv"); len(clk) < 2 || clk[0][2] != "clocks" {
		t.Fatalf("clocks.csv: %v", clk)
	}
}

// Exactly-once with key caching on: the final model must still be bit-identical
// to the offline replay (pushes resolve their keys from the servers' caches).
func TestFixedGradientsExactlyOnceWithKeyCache(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Consistency = ConsistencyConfig{Mode: "eventual"}
	cfg.Model.LearningRate = 1.0 / 128
	cfg.Workers.Count, cfg.Workers.Iterations = 4, 30
	cfg.Access = AccessConfig{Mode: "sparse", KeysPerIter: 40, ZipfS: 1.2, Scatter: true}
	cfg.Gradient = GradientConfig{Type: "fixed"}
	cfg.Optimizations = OptimizationsConfig{KeyCache: true}
	addr := startCluster(t, 3, cfg.Model.NumKeys, 2, cfg.Model.LearningRate)
	s, err := Run(context.Background(), cfg, addr, nil)
	if err != nil {
		t.Fatal(err)
	}
	if s.KeyCacheHits == 0 || s.KeyCacheMisses != 0 {
		t.Fatalf("key cache hits %d misses %d", s.KeyCacheHits, s.KeyCacheMisses)
	}
	if s.FixedExact == nil || !*s.FixedExact {
		t.Fatalf("fixed_exact %v, max diff %v", s.FixedExact, s.FixedMaxAbsDiff)
	}
}

// X1 with reduced precision: f64packed must still match the oracle to 1e-12;
// f32 must not (rounding), but stay close.
func TestOracleWithPrecisions(t *testing.T) {
	for _, tc := range []struct {
		precision string
		maxErr    float64
		exact     bool
	}{{"f64packed", 1e-12, true}, {"f32", 1e-4, false}} {
		cfg := baseConfig(t)
		cfg.Optimizations.Precision = tc.precision
		s, err := Run(context.Background(), cfg, startCluster(t, 2, cfg.Model.NumKeys, 2, 0.1), nil)
		if err != nil {
			t.Fatal(err)
		}
		e := *s.OracleMaxRelError
		if e > tc.maxErr || (!tc.exact && e < 1e-12) {
			t.Fatalf("%s: oracle max relative error %g", tc.precision, e)
		}
		t.Logf("%s: oracle max relative error %.3g", tc.precision, e)
	}
}

// The filter's cost: training stalls once every remaining error entry is below
// the threshold, so the final distance stays well above the unfiltered one,
// and a growing share of keys is filtered.
func TestFilterStallsNearThreshold(t *testing.T) {
	base := baseConfig(t)
	base.Workers.Iterations = 150 // unfiltered: 0.9^150 * ~24.5 ~ 3e-6
	sb, err := Run(context.Background(), base, startCluster(t, 2, base.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	f := baseConfig(t)
	f.Workers.Iterations = 150
	f.Optimizations.FilterThreshold = 0.01
	sf, err := Run(context.Background(), f, startCluster(t, 2, f.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	// 300 keys x width 2: once all |w - w*| < 0.01, the distance is at most 0.01*sqrt(600) ~ 0.245.
	if !(*sf.FinalDistance > 100**sb.FinalDistance && *sf.FinalDistance < 0.25) {
		t.Fatalf("final distance with filter %g, without %g", *sf.FinalDistance, *sb.FinalDistance)
	}
	if sf.FilteredFraction <= 0.1 || sb.FilteredFraction != 0 {
		t.Fatalf("filtered fraction %g (baseline %g)", sf.FilteredFraction, sb.FilteredFraction)
	}
	if sf.WireBytesSent >= sb.WireBytesSent {
		t.Fatalf("filter sent %d bytes, baseline %d", sf.WireBytesSent, sb.WireBytesSent)
	}
	t.Logf("final distance: baseline %.3g, filter %.3g; filtered fraction %.2f; bytes sent %d vs %d",
		*sb.FinalDistance, *sf.FinalDistance, sf.FilteredFraction, sb.WireBytesSent, sf.WireBytesSent)
}
