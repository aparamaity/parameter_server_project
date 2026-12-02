package harness

import (
	"context"
	"encoding/csv"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"dscoursework/paramserver"
)

// localControl lets the scenario engine change an in-process cluster, as
// Cluster does for real processes.
type localControl struct{ lc *paramserver.LocalCluster }

func (c localControl) KillServer(int) error { return nil }
func (c localControl) AddServer() (int, error) {
	id, err := c.lc.AddServer()
	return int(id), err
}
func (c localControl) RemoveServer(i int) error { return c.lc.RemoveServer(uint32(i)) }

func elasticCluster(t *testing.T, servers int, cfg *Config) *paramserver.LocalCluster {
	t.Helper()
	lc, err := paramserver.StartLocalCluster(servers, cfg.Model.NumKeys, cfg.Model.ValueWidth, paramserver.SGD(cfg.Model.LearningRate))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lc.Close)
	return lc
}

func eventOutcomes(t *testing.T, dir string) map[string]string {
	t.Helper()
	f, err := os.Open(filepath.Join(dir, "events.csv"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]string{}
	for _, r := range rows[1:] {
		out[r[1]] = r[3]
	}
	return out
}

// X5 in miniature: two servers join and one leaves while 4 workers train with
// fixed gradients; the run's own exactly-once check must pass.
func TestScenarioJoinAndRemoveUnderLoad(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Cluster.Servers = 2
	cfg.Consistency = ConsistencyConfig{Mode: "eventual"}
	cfg.Model.NumKeys, cfg.Model.LearningRate = 3000, 1.0/128
	cfg.Workers.Count, cfg.Workers.Iterations = 4, 150
	cfg.Workers.ComputeMs = Dist{Dist: "const", Mean: 1}
	cfg.Access = AccessConfig{Mode: "sparse", KeysPerIter: 60, ZipfS: 1.1, Scatter: true}
	cfg.Gradient = GradientConfig{Type: "fixed"}
	cfg.Scenario = []EventConfig{
		{At: iterAt(20), Action: "add_server", Args: []byte(`{"count": 2}`)},
		{At: iterAt(90), Action: "remove_server", Target: 1},
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	lc := elasticCluster(t, 2, cfg)
	s, err := Run(context.Background(), cfg, lc.ManagerAddr, localControl{lc})
	if err != nil {
		t.Fatal(err)
	}
	ev := eventOutcomes(t, cfg.Output.Dir)
	if !strings.HasPrefix(ev["add_server"], "ok") || !strings.HasPrefix(ev["remove_server"], "ok") {
		t.Fatalf("events: %v", ev)
	}
	if s.FixedExact == nil || !*s.FixedExact {
		t.Fatalf("fixed_exact %v, max diff %v", s.FixedExact, s.FixedMaxAbsDiff)
	}
	var m paramserver.OwnershipMap
	if err := lc.Manager.GetMap(struct{}{}, &m); err != nil {
		t.Fatal(err)
	}
	servers := map[uint32]bool{}
	for _, e := range m.Entries {
		servers[e.Server] = true
	}
	if len(servers) != 3 || servers[1] || m.Version != 4 {
		t.Fatalf("final map (version %d): %+v", m.Version, m.Entries)
	}
	t.Logf("events %v; %d pushes, exact", ev, s.PushesCompleted)
}

// X1 across a join: sequential mode, dense full-range pushes; the closed-form
// oracle must hold through the change of servers.
func TestScenarioSequentialOracleAcrossJoin(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Cluster.Servers = 2
	cfg.Model.NumKeys, cfg.Model.LearningRate = 2000, 0.05
	cfg.Workers.Count, cfg.Workers.Iterations = 4, 40
	cfg.Access = AccessConfig{Mode: "dense", RangeSize: 2000}
	cfg.Scenario = []EventConfig{{At: iterAt(10), Action: "add_server", Args: []byte(`{"count": 2}`)}}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	lc := elasticCluster(t, 2, cfg)
	s, err := Run(context.Background(), cfg, lc.ManagerAddr, localControl{lc})
	if err != nil {
		t.Fatal(err)
	}
	if ev := eventOutcomes(t, cfg.Output.Dir); !strings.HasPrefix(ev["add_server"], "ok") {
		t.Fatalf("events: %v", ev)
	}
	if s.OracleMaxRelError == nil || *s.OracleMaxRelError > 1e-9 || s.MaxStaleness != 0 {
		t.Fatalf("oracle error %v, staleness %d", s.OracleMaxRelError, s.MaxStaleness)
	}
}
