package harness

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func readCSV(t *testing.T, dir, name string) [][]string {
	t.Helper()
	f, err := os.Open(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	return rows
}

func iterAt(n int) Trigger        { return Trigger{Iteration: &n} }
func secondsAt(s float64) Trigger { return Trigger{TimeS: &s} }

type fakeControl struct{ killed []int }

func (f *fakeControl) KillServer(i int) error   { f.killed = append(f.killed, i); return nil }
func (f *fakeControl) AddServer() (int, error)  { return 0, nil }
func (f *fakeControl) RemoveServer(i int) error { return nil }

func TestKillWorkerAndAddWorker(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Consistency = ConsistencyConfig{Mode: "eventual"}
	cfg.Workers.Count, cfg.Workers.Iterations = 3, 40
	cfg.Workers.ComputeMs = Dist{Dist: "const", Mean: 2}
	cfg.Scenario = []EventConfig{
		{At: iterAt(5), Action: "kill_worker", Target: 1},
		{At: iterAt(10), Action: "add_worker", Args: json.RawMessage(`{"count": 1}`)},
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	s, err := Run(context.Background(), cfg, startCluster(t, 1, 300, 2, 0.1), nil)
	if err != nil {
		t.Fatalf("a killed worker must not count as a run error: %v", err)
	}
	events := readCSV(t, cfg.Output.Dir, "events.csv")
	if len(events) != 3 || events[1][3] != "ok" || !strings.HasPrefix(events[2][3], "ok: started workers [3]") {
		t.Fatalf("events.csv = %v", events)
	}
	perWorker := map[string]int{}
	first := map[string]int{}
	for _, r := range readCSV(t, cfg.Output.Dir, "iterations.csv")[1:] {
		it, _ := strconv.Atoi(r[1])
		if _, ok := first[r[0]]; !ok || it < first[r[0]] {
			first[r[0]] = it
		}
		perWorker[r[0]]++
	}
	if perWorker["0"] != 40 || perWorker["2"] != 40 {
		t.Fatalf("surviving workers should finish all 40 iterations: %v", perWorker)
	}
	if perWorker["1"] >= 40 {
		t.Fatalf("killed worker 1 completed %d iterations", perWorker["1"])
	}
	if first["3"] < 11 || perWorker["3"] != 40-first["3"]+1 {
		t.Fatalf("joined worker 3 should start at the current iteration (>= 11) and run to 40: first=%d n=%d", first["3"], perWorker["3"])
	}
	if len(s.Recovery) != 2 {
		t.Fatalf("expected a recovery record per fired event, got %+v", s.Recovery)
	}
}

func TestDelayLinkAddsLatency(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Workers.Iterations = 30
	cfg.Scenario = []EventConfig{
		{At: iterAt(10), Action: "delay_link", Args: json.RawMessage(`{"ms": 25, "jitter_ms": 0}`)},
	}
	// 2 servers: every pull spans both, so both per-server proxies must delay.
	if _, err := Run(context.Background(), cfg, startCluster(t, 2, 300, 2, 0.1), nil); err != nil {
		t.Fatal(err)
	}
	for _, r := range readCSV(t, cfg.Output.Dir, "ops.csv")[1:] {
		if r[3] != "pull" {
			continue
		}
		it, _ := strconv.Atoi(r[2])
		lat, _ := strconv.ParseFloat(r[7], 64)
		// Request and reply are each delayed by 25 ms, so a pull takes at least 50 ms.
		if it >= 14 && lat < 45 {
			t.Fatalf("iteration %d pull took %.1f ms after a 25 ms link delay", it, lat)
		}
		if it <= 8 && lat > 20 {
			t.Fatalf("iteration %d pull took %.1f ms before any delay", it, lat)
		}
	}
}

func TestKillServerUnsupportedAndUnfiredEvents(t *testing.T) {
	cfg := baseConfig(t)
	cfg.Workers.Iterations = 5
	cfg.Scenario = []EventConfig{
		{At: secondsAt(0), Action: "kill_server", Target: 0},
		{At: secondsAt(0), Action: "partition"},
		{At: iterAt(1000), Action: "kill_worker", Target: 0},
	}
	ctl := &fakeControl{}
	if _, err := Run(context.Background(), cfg, startCluster(t, 1, 300, 2, 0.1), ctl); err != nil {
		t.Fatal(err)
	}
	if len(ctl.killed) != 1 || ctl.killed[0] != 0 {
		t.Fatalf("kill_server should call the cluster control once for server 0: %v", ctl.killed)
	}
	out := map[string]string{}
	for _, r := range readCSV(t, cfg.Output.Dir, "events.csv")[1:] {
		out[r[1]] = r[3]
	}
	if out["kill_server"] != "ok" || !strings.HasPrefix(out["partition"], "unsupported") ||
		!strings.HasPrefix(out["kill_worker"], "not fired") {
		t.Fatalf("event outcomes: %v", out)
	}
}

func TestOracleTraceSingleWorker(t *testing.T) {
	cfg := baseConfig(t)
	s, err := Run(context.Background(), cfg, startCluster(t, 1, 300, 2, 0.1), nil)
	if err != nil {
		t.Fatal(err)
	}
	rows := readCSV(t, cfg.Output.Dir, "oracle.csv")
	if len(rows) != 1+25 || s.OracleMaxRelError == nil || *s.OracleMaxRelError > 1e-12 {
		t.Fatalf("oracle.csv rows=%d max rel error=%v", len(rows), s.OracleMaxRelError)
	}
}

func TestRecoveryComputation(t *testing.T) {
	sec := int64(time.Second)
	var pushes []int64
	// 100 pushes/s for 6 s, a 2 s outage, then 100 pushes/s again.
	for ts := int64(0); ts < 6*sec; ts += sec / 100 {
		pushes = append(pushes, ts)
	}
	for ts := 8 * sec; ts < 12*sec; ts += sec / 100 {
		pushes = append(pushes, ts)
	}
	series := throughputSeries(pushes, 0, 12*sec)
	r := recovery(series, EventRecord{TsNs: 6 * sec, Action: "kill_server"})
	if r.ThetaPre < 95 || r.ThetaPre > 105 {
		t.Fatalf("theta_pre = %v, want about 100", r.ThetaPre)
	}
	// Throughput is back to >= 90/s once the 1 s window holds >= 90 new pushes: about 8.9 s.
	if r.RecoveryS == nil || *r.RecoveryS < 2.8 || *r.RecoveryS > 3.1 {
		t.Fatalf("recovery = %v, want about 2.9 s", r.RecoveryS)
	}
	never := recovery(throughputSeries(pushes[:600], 0, 12*sec), EventRecord{TsNs: 6 * sec})
	if never.RecoveryS != nil {
		t.Fatalf("throughput never recovers, but got %v", *never.RecoveryS)
	}
	// A steady 100 pushes/s with an event that changes nothing: no dip, recovery 0.
	var steady []int64
	for ts := int64(0); ts < 10*sec; ts += sec / 100 {
		steady = append(steady, ts)
	}
	flat := recovery(throughputSeries(steady, 0, 10*sec), EventRecord{TsNs: 6 * sec})
	if flat.RecoveryS == nil || *flat.RecoveryS != 0 {
		t.Fatalf("no dip should give recovery 0, got %v", flat.RecoveryS)
	}
	// The run ends right after the event (all workers failed): never recovered.
	ended := recovery(throughputSeries(steady, 0, 6*sec+sec/10), EventRecord{TsNs: 6 * sec})
	if ended.RecoveryS != nil {
		t.Fatalf("run ended after the event: recovery should be null, got %v", *ended.RecoveryS)
	}
}

func TestProgressWithJoinAndLeave(t *testing.T) {
	p := NewProgress()
	p.Add(0, 1)
	p.Add(1, 1)
	p.Complete(0, 2) // out of order: 1 not yet done
	if p.Min() != 0 {
		t.Fatalf("min = %d, want 0", p.Min())
	}
	p.Complete(0, 1)
	p.Complete(1, 1)
	if p.Min() != 1 {
		t.Fatalf("min = %d, want 1", p.Min())
	}
	p.Remove(1) // killed: no longer holds back the minimum
	if p.Min() != 2 {
		t.Fatalf("min = %d, want 2", p.Min())
	}
	p.Add(2, 5) // joins at iteration 5: counts as having done 4
	if p.Min() != 2 {
		t.Fatalf("min = %d, want 2", p.Min())
	}
}
