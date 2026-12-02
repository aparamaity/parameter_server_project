package harness

import (
	"context"
	"encoding/json"
	"testing"
	"time"
)

// X1 with m = 4 workers: in sequential mode every worker reads exactly w(t-1),
// so the brief's formula |1 - eta*m|^t ||w*|| must hold to numerical precision.
// Without server-side barriers (Part B) this was off by orders of magnitude.
func TestSequentialFourWorkersMatchesOracle(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Workers.Count = 4
	cfg.Model.LearningRate = 0.1 // eta*m = 0.4: contraction factor 0.6 per iteration
	s, err := Run(context.Background(), cfg, startCluster(t, 2, cfg.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	if s.OracleMaxRelError == nil || *s.OracleMaxRelError > 1e-12 {
		t.Fatalf("oracle max relative error %v with 4 workers on 2 servers", s.OracleMaxRelError)
	}
	if s.MaxStaleness != 0 {
		t.Fatalf("sequential mode: max staleness %d, want 0", s.MaxStaleness)
	}
}

func stragglerConfig(t *testing.T, mode string, tau int) *Config {
	cfg := baseConfig(t)
	cfg.Consistency = ConsistencyConfig{Mode: mode, Tau: tau}
	cfg.Workers.Count, cfg.Workers.Iterations = 4, 40
	cfg.Workers.ComputeMs = Dist{Dist: "const", Mean: 2}
	cfg.Workers.Stragglers = Stragglers{Fraction: 0.25, Slowdown: 5} // worker 0 is 5x slower
	cfg.Access = AccessConfig{Mode: "sparse", KeysPerIter: 30, ZipfS: 1.2, Scatter: true}
	return cfg
}

// Bounded delay: the server-reported staleness never exceeds tau, even with a
// straggler; eventual consistency on the same workload exceeds it.
func TestBoundedDelayBoundsStaleness(t *testing.T) {
	b := stragglerConfig(t, "bounded", 2)
	sb, err := Run(context.Background(), b, startCluster(t, 2, b.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	if sb.MaxStaleness > 2 {
		t.Fatalf("bounded tau=2: max staleness %d", sb.MaxStaleness)
	}
	e := stragglerConfig(t, "eventual", 0)
	se, err := Run(context.Background(), e, startCluster(t, 2, e.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	if se.MaxStaleness <= 2 {
		t.Fatalf("eventual: max staleness %d, expected the straggler to push it above 2", se.MaxStaleness)
	}
}

// Membership changes must not deadlock sequential barriers: a killed worker is
// deregistered, and joiners are awaited from their start iteration on.
func TestSequentialSurvivesKillAndJoin(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Workers.Count, cfg.Workers.Iterations = 3, 30
	cfg.Scenario = []EventConfig{
		{At: iterAt(5), Action: "kill_worker", Target: 1},
		{At: iterAt(10), Action: "add_worker", Args: json.RawMessage(`{"count": 2}`)},
	}
	s, err := Run(context.Background(), cfg, startCluster(t, 2, cfg.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	if s.MaxStaleness != 0 {
		t.Fatalf("max staleness %d, want 0", s.MaxStaleness)
	}
	// Only the killed worker's in-flight call may fail (its context is cancelled).
	for _, r := range readCSV(t, cfg.Output.Dir, "ops.csv")[1:] {
		if r[8] != "OK" && r[1] != "1" {
			t.Fatalf("worker %s op %s failed: %s", r[1], r[3], r[8])
		}
	}
}

// Regression test for a start-up race: workers must all be registered before
// any of them starts, or the first worker's iteration-1 push completes a
// sequential barrier without the others. The hook delays each registration so
// that, with the old code, worker 0 always runs ahead of the others.
func TestSequentialStartupRegistersEveryoneFirst(t *testing.T) {
	afterConnect = func(id int) { time.Sleep(30 * time.Millisecond) }
	defer func() { afterConnect = nil }()
	cfg := baseConfig(t)
	cfg.Workers.Count, cfg.Workers.Iterations = 4, 10
	s, err := Run(context.Background(), cfg, startCluster(t, 2, cfg.Model.NumKeys, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	if *s.OracleMaxRelError > 1e-12 {
		t.Fatalf("oracle max relative error %g: a barrier completed without every worker", *s.OracleMaxRelError)
	}
}
