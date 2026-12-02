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
	"strings"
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
	Dropped   int // push only: keys the threshold filter did not send (Part D); not in ops.csv
}

// IterRecord is one row of iterations.csv.
type IterRecord struct {
	Worker    int
	Iteration int
	TStartNs  int64
	TEndNs    int64
	Staleness int // (t-1) minus the iteration all workers' updates are known to be included up to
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

// OracleRecord is one row of oracle.csv: the distance seen by worker 0's pull
// after `Iteration` iterations, against the brief's closed form (section 5.5).
type OracleRecord struct {
	Iteration int
	Measured  float64
	Expected  float64
}

// RecoveryRecord reports the brief's recovery time for one scenario event:
// theta(t) = completed pushes in the last 1 s; theta_pre = median theta over
// the 5 s before the event; T_rec = first t after the event with
// theta(t) >= 0.9 * theta_pre, minus the event time. Nil if never reached.
type RecoveryRecord struct {
	Action    string   `json:"action"`
	TsNs      int64    `json:"ts_ns"`
	ThetaPre  float64  `json:"theta_pre_pushes_per_s"`
	RecoveryS *float64 `json:"recovery_s"` // null: throughput never returned to 90% before the run ended
	Note      string   `json:"note,omitempty"`
}

// ClockRecord is one row of clocks.csv: the cluster's per-range vector clock count.
type ClockRecord struct {
	TsNs      int64
	Iteration int
	Clocks    int // logical clocks, summed over servers
	Segments  int // physical segments stored
}

// Metrics is safe for concurrent use by all workers.
type Metrics struct {
	clocks []ClockRecord
	mu     sync.Mutex
	ops    []OpRecord
	iters  []IterRecord
	conv   []ConvRecord
	events []EventRecord
	oracle []OracleRecord
	series []ThroughputPoint // computed by Summarise
}

// ThroughputPoint is one row of throughput.csv.
type ThroughputPoint struct {
	TsNs         int64
	PushesPerSec float64
}

func (m *Metrics) Clock(r ClockRecord) {
	m.mu.Lock()
	m.clocks = append(m.clocks, r)
	m.mu.Unlock()
}

func (m *Metrics) Oracle(r OracleRecord) {
	m.mu.Lock()
	m.oracle = append(m.oracle, r)
	m.mu.Unlock()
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
	Experiment           string           `json:"experiment"`
	Seed                 uint64           `json:"seed"`
	Servers              int              `json:"servers"`
	Workers              int              `json:"workers"`
	Iterations           int              `json:"iterations"`
	Consistency          string           `json:"consistency"`
	Tau                  int              `json:"tau"` // -1 means infinite (eventual)
	DurationS            float64          `json:"duration_s"`
	PushesCompleted      int              `json:"pushes_completed"`
	ThroughputPushesPerS float64          `json:"throughput_pushes_per_s"`
	Push                 Percentiles      `json:"push_latency"`
	Pull                 Percentiles      `json:"pull_latency"`
	FailedOps            int              `json:"failed_ops"`
	RetriedOps           int              `json:"retried_ops"`         // ops that hit a stale map or an unreachable server and were re-sent
	WireBytesSent        int64            `json:"wire_bytes_sent"`     // all worker connections, exact
	WireBytesReceived    int64            `json:"wire_bytes_received"` // all worker connections, exact
	PayloadBytesOut      int64            `json:"payload_bytes_out"`
	PayloadBytesIn       int64            `json:"payload_bytes_in"`
	InitialDistance      float64          `json:"initial_distance"`
	FinalDistance        *float64         `json:"final_distance"` // null if the model could not be read at the end (e.g. server killed)
	MaxStaleness         int              `json:"max_staleness"`
	MeanStaleness        float64          `json:"mean_staleness"`
	OracleMaxRelError    *float64         `json:"oracle_max_rel_error,omitempty"` // dense full-range target_diff runs only
	FixedExact           *bool            `json:"fixed_exact,omitempty"`          // gradient "fixed": final model bit-identical to the offline replay
	FixedMaxAbsDiff      *float64         `json:"fixed_max_abs_diff,omitempty"`   // and the largest difference from it
	Recovery             []RecoveryRecord `json:"recovery"`
	WorkerErrors         []string         `json:"worker_errors"`
	ClockCount           *int             `json:"clock_count"`       // final logical per-range clocks (null if unavailable)
	ClockSegments        *int             `json:"clock_segments"`    // final physical segments stored
	ClocksPerServer      []int            `json:"clocks_per_server"` // final logical clocks per server id
	KeyCacheHits         int64            `json:"key_cache_hits"`    // Part D: pushes resolved from the servers' key caches
	KeyCacheMisses       int64            `json:"key_cache_misses"`  // Part D: pushes that had to resend their key list
	FilteredKeys         int64            `json:"filtered_keys"`     // Part D: pushed keys dropped by the threshold filter
	FilteredFraction     float64          `json:"filtered_fraction"` // filtered_keys / keys in completed pushes
}

// throughputStep is the sampling interval of theta(t); the window is 1 s (brief 5.7).
const throughputStep = 100 * time.Millisecond

// Summarise computes the aggregate figures from the recorded operations.
// startNs/endNs bound the run, for the throughput timeline.
func (m *Metrics) Summarise(s *Summary, startNs, endNs int64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var push, pull []float64
	var pushTimes []int64
	var pushedKeys int64
	for _, o := range m.ops {
		if o.Op == "push" && o.Status == "OK" {
			pushTimes = append(pushTimes, o.TsNs)
		}
	}
	m.series = throughputSeries(pushTimes, startNs, endNs)
	s.Recovery = []RecoveryRecord{}
	for _, e := range m.events {
		if !strings.HasPrefix(e.Outcome, "ok") {
			continue // only events that actually changed the system
		}
		s.Recovery = append(s.Recovery, recovery(m.series, e))
	}
	if len(m.oracle) > 0 {
		worst := 0.0
		for _, o := range m.oracle {
			if o.Expected > 0 {
				worst = max(worst, math.Abs(o.Measured-o.Expected)/o.Expected)
			}
		}
		s.OracleMaxRelError = &worst
	}
	for _, o := range m.ops {
		if o.Status != "OK" {
			s.FailedOps++
			continue
		}
		if o.Retries > 0 {
			s.RetriedOps++
		}
		s.PayloadBytesOut += o.BytesOut
		s.PayloadBytesIn += o.BytesIn
		if o.Op == "push" {
			push = append(push, o.LatencyMs)
			s.FilteredKeys += int64(o.Dropped)
			pushedKeys += int64(o.NKeys)
		} else {
			pull = append(pull, o.LatencyMs)
		}
	}
	s.Push, s.Pull = percentiles(push), percentiles(pull)
	if pushedKeys > 0 {
		s.FilteredFraction = float64(s.FilteredKeys) / float64(pushedKeys)
	}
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

// throughputSeries samples theta(t) = pushes completed in (t - 1 s, t] every
// throughputStep, from the first full window after the start to the end.
func throughputSeries(pushTimes []int64, startNs, endNs int64) []ThroughputPoint {
	slices.Sort(pushTimes)
	var out []ThroughputPoint
	window, step := int64(time.Second), int64(throughputStep)
	lo, hi := 0, 0
	for t := startNs + step; t <= endNs; t += step {
		for hi < len(pushTimes) && pushTimes[hi] <= t {
			hi++
		}
		for lo < hi && pushTimes[lo] <= t-window {
			lo++
		}
		// Before 1 s has elapsed, scale the partial window up to a per-second rate.
		span := min(window, t-startNs)
		out = append(out, ThroughputPoint{TsNs: t, PushesPerSec: float64(hi-lo) * float64(time.Second) / float64(span)})
	}
	return out
}

func recovery(series []ThroughputPoint, e EventRecord) RecoveryRecord {
	r := RecoveryRecord{Action: e.Action, TsNs: e.TsNs}
	var pre []float64
	for _, p := range series {
		if p.TsNs < e.TsNs && p.TsNs >= e.TsNs-int64(5*time.Second) {
			pre = append(pre, p.PushesPerSec)
		}
	}
	if len(pre) == 0 {
		r.Note = "no throughput samples before the event"
		return r
	}
	slices.Sort(pre)
	r.ThetaPre = pre[len(pre)/2]
	if len(pre) < 50 {
		r.Note = fmt.Sprintf("only %.1f s of history before the event (brief uses 5 s)", float64(len(pre))*throughputStep.Seconds())
	}
	// Interpretation of the brief's definition: theta(t) uses a 1 s sliding window,
	// so just after any event it still counts pre-event pushes and is >= 0.9*theta_pre.
	// Read literally, every event would "recover" within one sample. We therefore
	// look for the dip first: the first sample after the event with
	// theta < 0.9*theta_pre. If there is none, recovery is 0. Otherwise T_rec is
	// the first sample after the dip with theta >= 0.9*theta_pre, minus t_f.
	threshold := 0.9 * r.ThetaPre
	dipped, after := false, 0
	for _, p := range series {
		if p.TsNs <= e.TsNs {
			continue
		}
		after++
		if !dipped {
			dipped = p.PushesPerSec < threshold
			continue
		}
		if p.PushesPerSec >= threshold {
			v := float64(p.TsNs-e.TsNs) / float64(time.Second)
			r.RecoveryS = &v
			return r
		}
	}
	if after < 10 { // less than 1 s of samples after the event: cannot judge recovery
		r.Note = strings.TrimPrefix(r.Note+"; run ended within 1 s of the event: not recovered", "; ")
		return r
	}
	if !dipped {
		zero := 0.0
		r.RecoveryS = &zero
		r.Note = strings.TrimPrefix(r.Note+"; no dip below 90% of theta_pre", "; ")
	}
	return r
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
	thr := [][]string{{"ts_ns", "pushes_per_s"}}
	for _, p := range m.series {
		thr = append(thr, []string{i64(p.TsNs), f64(p.PushesPerSec)})
	}
	clk := [][]string{{"ts_ns", "iteration", "clocks", "clock_segments"}}
	for _, c := range m.clocks {
		clk = append(clk, []string{i64(c.TsNs), itoa(c.Iteration), itoa(c.Clocks), itoa(c.Segments)})
	}
	files := map[string][][]string{"ops.csv": ops, "iterations.csv": iters, "convergence.csv": conv,
		"events.csv": events, "throughput.csv": thr, "clocks.csv": clk}
	if len(m.oracle) > 0 {
		orc := [][]string{{"iteration", "measured_dist", "oracle_dist", "rel_error"}}
		for _, o := range m.oracle {
			rel := math.Abs(o.Measured-o.Expected) / o.Expected
			orc = append(orc, []string{itoa(o.Iteration), f64(o.Measured), f64(o.Expected), f64(rel)})
		}
		files["oracle.csv"] = orc
	}
	for name, rows := range files {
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
