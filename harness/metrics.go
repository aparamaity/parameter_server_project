package harness

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"time"
)

// OpRecord is one row of ops.csv (brief section 5.7).
//
// BytesOut/BytesIn are the *application payload* of the operation (8 bytes per
// key id and per float64 value), computed from the request itself. Several RPCs
// share one TCP connection, so exact wire bytes cannot be attributed to a single
// operation. Exact wire totals per run are reported in summary.json instead.
type OpRecord struct {
	TsNs      int64
	Worker    int
	Iteration int
	Op        string // push | pull
	NKeys     int
	BytesOut  int64
	BytesIn   int64
	LatencyMs float64
	Status    string // OK or the error text
	Retries   int
}

// IterRecord is one row of iterations.csv.
type IterRecord struct {
	Worker    int
	Iteration int
	TStartNs  int64
	TEndNs    int64
	Staleness int
}

// ConvRecord is one row of convergence.csv.
type ConvRecord struct {
	TsNs      int64
	Iteration int
	Dist      float64
	Source    string // observer | final
}

// EventRecord is one row of events.csv.
type EventRecord struct {
	TsNs    int64
	Action  string
	Args    string
	Outcome string
}

// Metrics is safe for concurrent use by all workers.
type Metrics struct {
	mu     sync.Mutex
	ops    []OpRecord
	iters  []IterRecord
	conv   []ConvRecord
	events []EventRecord
}

func (m *Metrics) Op(r OpRecord) {
	m.mu.Lock()
	m.ops = append(m.ops, r)
	m.mu.Unlock()
}

func (m *Metrics) Iter(r IterRecord) {
	m.mu.Lock()
	m.iters = append(m.iters, r)
	m.mu.Unlock()
}

func (m *Metrics) Conv(r ConvRecord) {
	m.mu.Lock()
	m.conv = append(m.conv, r)
	m.mu.Unlock()
}

func (m *Metrics) Event(r EventRecord) {
	m.mu.Lock()
	m.events = append(m.events, r)
	m.mu.Unlock()
}

// Percentiles summarises a latency distribution in milliseconds.
type Percentiles struct {
	Count int     `json:"count"`
	P50   float64 `json:"p50_ms"`
	P99   float64 `json:"p99_ms"`
	Mean  float64 `json:"mean_ms"`
	Max   float64 `json:"max_ms"`
}

// Summary is written to summary.json.
type Summary struct {
	Experiment           string      `json:"experiment"`
	Seed                 uint64      `json:"seed"`
	Servers              int         `json:"servers"`
	Workers              int         `json:"workers"`
	Iterations           int         `json:"iterations"`
	Consistency          string      `json:"consistency"`
	Tau                  int         `json:"tau"` // -1 means infinite (eventual)
	DurationS            float64     `json:"duration_s"`
	PushesCompleted      int         `json:"pushes_completed"`
	ThroughputPushesPerS float64     `json:"throughput_pushes_per_s"`
	Push                 Percentiles `json:"push_latency"`
	Pull                 Percentiles `json:"pull_latency"`
	FailedOps            int         `json:"failed_ops"`
	WireBytesSent        int64       `json:"wire_bytes_sent"`     // all worker connections, exact
	WireBytesReceived    int64       `json:"wire_bytes_received"` // all worker connections, exact
	PayloadBytesOut      int64       `json:"payload_bytes_out"`
	PayloadBytesIn       int64       `json:"payload_bytes_in"`
	InitialDistance      float64     `json:"initial_distance"`
	FinalDistance        float64     `json:"final_distance"`
	MaxStaleness         int         `json:"max_staleness"`
	MeanStaleness        float64     `json:"mean_staleness"`
}

// Summarise computes the aggregate figures from the recorded operations.
func (m *Metrics) Summarise(s *Summary) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var push, pull []float64
	for _, o := range m.ops {
		if o.Status != "OK" {
			s.FailedOps++
			continue
		}
		s.PayloadBytesOut += o.BytesOut
		s.PayloadBytesIn += o.BytesIn
		if o.Op == "push" {
			push = append(push, o.LatencyMs)
		} else {
			pull = append(pull, o.LatencyMs)
		}
	}
	s.Push, s.Pull = percentiles(push), percentiles(pull)
	s.PushesCompleted = len(push)
	if s.DurationS > 0 {
		s.ThroughputPushesPerS = float64(len(push)) / s.DurationS
	}
	total := 0
	for _, it := range m.iters {
		total += it.Staleness
		s.MaxStaleness = max(s.MaxStaleness, it.Staleness)
	}
	if len(m.iters) > 0 {
		s.MeanStaleness = float64(total) / float64(len(m.iters))
	}
}

// percentiles uses the nearest-rank method.
func percentiles(xs []float64) Percentiles {
	if len(xs) == 0 {
		return Percentiles{}
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	rank := func(p float64) float64 {
		i := int(math.Ceil(p*float64(len(s)))) - 1
		return s[max(0, min(i, len(s)-1))]
	}
	sum := 0.0
	for _, x := range s {
		sum += x
	}
	return Percentiles{Count: len(s), P50: rank(0.50), P99: rank(0.99), Mean: sum / float64(len(s)), Max: s[len(s)-1]}
}

// WriteFiles writes ops.csv, iterations.csv, convergence.csv, events.csv and summary.json into dir.
func (m *Metrics) WriteFiles(dir string, s *Summary) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	i64 := func(v int64) string { return strconv.FormatInt(v, 10) }
	itoa := strconv.Itoa
	f64 := func(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

	ops := [][]string{{"ts_ns", "worker", "iteration", "op", "n_keys", "bytes_out", "bytes_in", "latency_ms", "status", "retries"}}
	for _, o := range m.ops {
		ops = append(ops, []string{i64(o.TsNs), itoa(o.Worker), itoa(o.Iteration), o.Op, itoa(o.NKeys),
			i64(o.BytesOut), i64(o.BytesIn), f64(o.LatencyMs), o.Status, itoa(o.Retries)})
	}
	iters := [][]string{{"worker", "iteration", "t_start", "t_end", "staleness"}}
	for _, it := range m.iters {
		iters = append(iters, []string{itoa(it.Worker), itoa(it.Iteration), i64(it.TStartNs), i64(it.TEndNs), itoa(it.Staleness)})
	}
	conv := [][]string{{"ts_ns", "iteration", "dist_to_target", "source"}}
	for _, c := range m.conv {
		conv = append(conv, []string{i64(c.TsNs), itoa(c.Iteration), f64(c.Dist), c.Source})
	}
	events := [][]string{{"ts_ns", "action", "args", "outcome"}}
	for _, e := range m.events {
		events = append(events, []string{i64(e.TsNs), e.Action, e.Args, e.Outcome})
	}
	for name, rows := range map[string][][]string{"ops.csv": ops, "iterations.csv": iters, "convergence.csv": conv, "events.csv": events} {
		if err := writeCSV(filepath.Join(dir, name), rows); err != nil {
			return err
		}
	}
	js, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "summary.json"), append(js, '\n'), 0o644)
}

func writeCSV(path string, rows [][]string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := csv.NewWriter(f)
	if err := w.WriteAll(rows); err != nil {
		f.Close()
		return fmt.Errorf("%s: %w", path, err)
	}
	return f.Close()
}

func nowNs() int64 { return time.Now().UnixNano() }

func msSince(t time.Time) float64 { return float64(time.Since(t)) / float64(time.Millisecond) }
