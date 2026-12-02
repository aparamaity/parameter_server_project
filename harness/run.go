package harness

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	"dscoursework/paramserver"
)

// runState is one experiment in progress. Workers can be added and killed while
// it runs (scenario actions), so they are tracked in a map guarded by mu.
type runState struct {
	cfg      *Config
	wl       *Workload
	metrics  *Metrics
	progress *Progress
	addr     string
	ctl      Control
	start    time.Time
	ctx      context.Context // cancelled when the run ends

	mu      sync.Mutex
	workers map[int]*workerHandle
	clients []*paramserver.Client // every client ever opened, for wire-byte totals
	proxies map[int]*workerLinks  // per-worker link proxies; nil when no delay_link event exists
	nextID  int
	errs    []error
	active  int        // workers still running; guarded by mu
	idle    *sync.Cond // signalled when active drops to zero
	ended   bool       // set once the run is over: no more workers may start

	actions sync.WaitGroup // background cluster changes (add_server, remove_server)

	scMu      sync.Mutex    // guards the scenario state below
	scPending []EventConfig // events not yet fired
	scEnded   bool
}

type workerHandle struct {
	w      *worker
	cancel context.CancelFunc
	killed bool
}

// Run executes one experiment against the cluster whose manager is at addr and writes all
// metric files into cfg.Output.Dir (unless empty). ctl may be nil, in which case
// kill_server events are recorded as errors.
//
// Every worker gets its own client connection, so one worker's traffic never
// queues behind another's on the same socket. A separate observer client
// periodically pulls the whole model to measure convergence (brief 5.1).
func Run(ctx context.Context, cfg *Config, addr string, ctl Control) (*Summary, error) {
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	rs := &runState{
		cfg: cfg, wl: NewWorkload(cfg), metrics: &Metrics{}, progress: NewProgress(),
		addr: addr, ctl: ctl, ctx: runCtx, workers: map[int]*workerHandle{},
		scPending: append([]EventConfig(nil), cfg.Scenario...),
	}
	rs.idle = sync.NewCond(&rs.mu)
	for _, e := range cfg.Scenario {
		if e.Action == "delay_link" {
			rs.proxies = map[int]*workerLinks{}
		}
	}
	defer rs.closeAll()

	observer, err := paramserver.Connect(addr, observerID) // the observer is never delayed
	if err != nil {
		return nil, fmt.Errorf("observer: %w", err)
	}
	defer observer.Close()

	rs.start = time.Now()
	if _, err := rs.addWorkers(cfg.Workers.Count); err != nil {
		return nil, err
	}

	scenarioDone := make(chan struct{})
	go func() { defer close(scenarioDone); rs.runScenarioTicker(runCtx) }()
	obsDone := make(chan struct{})
	go func() { defer close(obsDone); rs.observe(runCtx, observer) }()

	rs.mu.Lock()
	for rs.active > 0 { // all workers finished, failed or were killed
		rs.idle.Wait()
	}
	rs.ended = true
	rs.mu.Unlock()
	duration := time.Since(rs.start)
	rs.actions.Wait() // a cluster change may still be finishing
	cancel()
	<-scenarioDone
	<-obsDone

	s := &Summary{
		Experiment: cfg.Experiment, Seed: cfg.Seed, Servers: cfg.Cluster.Servers,
		Workers: cfg.Workers.Count, Iterations: cfg.Workers.Iterations,
		Consistency: cfg.Consistency.Mode, Tau: cfg.Consistency.TauValue(),
		DurationS: duration.Seconds(), InitialDistance: norm(rs.wl.Target),
		WorkerErrors: []string{}, // always a list in summary.json, never null
	}
	rs.mu.Lock()
	for _, c := range rs.clients {
		s.WireBytesSent += c.BytesSent()
		s.WireBytesReceived += c.BytesReceived()
	}
	for _, e := range rs.errs {
		s.WorkerErrors = append(s.WorkerErrors, e.Error())
	}
	runErr := errors.Join(rs.errs...)
	rs.mu.Unlock()

	if st, err := observer.Stats(); err == nil {
		segs := 0
		s.ClocksPerServer = make([]int, len(st.Servers))
		for i, sv := range st.Servers {
			s.ClocksPerServer[i] = sv.Clocks
			segs += sv.ClockSegments
		}
		s.ClockCount, s.ClockSegments = &st.Clocks, &segs
		for _, sv := range st.Servers {
			s.KeyCacheHits += sv.KeyCacheHits
			s.KeyCacheMisses += sv.KeyCacheMisses
		}
		rs.metrics.Clock(ClockRecord{TsNs: nowNs(), Iteration: rs.progress.Min(), Clocks: st.Clocks, Segments: segs})
	}
	if model, err := pullModel(ctx, observer, cfg); err == nil {
		d := distance(model, rs.wl.Target)
		s.FinalDistance = &d
		rs.metrics.Conv(ConvRecord{TsNs: nowNs(), Iteration: rs.progress.Min(), Dist: d, Source: "final"})
		if fixedCheckApplies(cfg) && len(s.WorkerErrors) == 0 {
			diff := maxAbsDiff(model, FixedExpected(cfg))
			exact := diff == 0
			s.FixedMaxAbsDiff, s.FixedExact = &diff, &exact
		}
	}
	rs.metrics.Summarise(s, rs.start.UnixNano(), rs.start.Add(duration).UnixNano())
	if cfg.Output.Dir != "" {
		if err := rs.metrics.WriteFiles(cfg.Output.Dir, s); err != nil {
			return s, err
		}
	}
	return s, runErr
}

// addWorkers starts n new workers. Workers added mid-run join at the current
// iteration of the slowest worker, rather than starting again from iteration 1.
//
// Two phases: every new worker first connects and registers with the manager,
// and only then do any of them start. Otherwise the first worker could push
// iteration 1 before the others are registered, and a sequential barrier would
// complete without them (a start-up race found during the Part D experiments).
func (rs *runState) addWorkers(n int) ([]int, error) {
	startIter := rs.progress.Min() + 1
	var ids []int
	var starts []func()
	defer func() { // phase 2: start everyone who registered, even if a later Connect failed
		for _, start := range starts {
			start()
		}
	}()
	for i := 0; i < n; i++ {
		rs.mu.Lock()
		if rs.ended {
			rs.mu.Unlock()
			return ids, fmt.Errorf("run has ended")
		}
		id := rs.nextID
		rs.nextID++
		// Registered workers are awaited by sequential barriers and bounded pulls (C4).
		precision, _ := paramserver.ParsePrecision(rs.cfg.Optimizations.Precision) // validated in Config.Validate
		opts := paramserver.ConnectOptions{Register: true, StartIteration: uint64(startIter),
			KeyCache: rs.cfg.Optimizations.KeyCache, Precision: precision,
			FilterThreshold: rs.cfg.Optimizations.FilterThreshold}
		if rs.proxies != nil {
			links := &workerLinks{proxies: map[string]*linkProxy{}}
			rs.proxies[id] = links
			opts.RewriteAddr = links.rewrite
		}
		rs.mu.Unlock()

		// Fixed worker id, so task ids never collide between workers.
		c, err := paramserver.Connect(rs.addr, uint32(id), opts)
		if err != nil {
			return ids, fmt.Errorf("worker %d: %w", id, err)
		}
		if afterConnect != nil {
			afterConnect(id)
		}
		wctx, cancel := context.WithCancel(rs.ctx)
		w := &worker{id: id, start: startIter, cfg: rs.cfg, stream: rs.wl.Stream(id), client: c,
			metrics: rs.metrics, progress: rs.progress, beforeIter: rs.pollScenario}
		if id == 0 && rs.oracleApplies() {
			w.onPull = rs.oracleHook
		}
		h := &workerHandle{w: w, cancel: cancel}
		rs.progress.Add(id, startIter)

		rs.mu.Lock()
		rs.workers[id] = h
		rs.clients = append(rs.clients, c)
		rs.active++
		rs.mu.Unlock()

		starts = append(starts, func() {
			go func() {
				err := w.run(wctx)
				rs.mu.Lock()
				defer rs.mu.Unlock()
				if err != nil && !h.killed {
					rs.errs = append(rs.errs, fmt.Errorf("worker %d: %w", id, err))
				}
				rs.active--
				if rs.active == 0 {
					rs.idle.Broadcast()
				}
			}()
		})
		ids = append(ids, id)
	}
	return ids, nil
}

// killWorker terminates a worker abruptly (kill_worker): its context is
// cancelled, it is deregistered, and its connections are closed, so in-flight
// calls fail immediately.
// Pushes that already reached the server may still have been applied.
func (rs *runState) killWorker(id int) error {
	rs.mu.Lock()
	h, ok := rs.workers[id]
	if ok {
		h.killed = true
	}
	rs.mu.Unlock()
	if !ok {
		return fmt.Errorf("no worker %d", id)
	}
	rs.progress.Remove(id)
	h.cancel()
	// Deregister so barriers and bounded pulls stop waiting for it. This stands in
	// for instant failure detection; real heartbeat detection is Part F4.
	leaveErr := h.w.client.Leave()
	if err := h.w.client.Close(); err != nil {
		return err
	}
	return leaveErr
}

// setDelay applies delay_link to one worker's link, or to every link if worker < 0.
func (rs *runState) setDelay(worker int, ms, jitter int64) error {
	rs.mu.Lock()
	defer rs.mu.Unlock()
	if rs.proxies == nil {
		return fmt.Errorf("link proxies not enabled")
	}
	if worker < 0 {
		for _, l := range rs.proxies {
			l.set(ms, jitter)
		}
		return nil
	}
	l, ok := rs.proxies[worker]
	if !ok {
		return fmt.Errorf("no worker %d", worker)
	}
	l.set(ms, jitter)
	return nil
}

// afterConnect is a test hook, called after each worker connects (nil otherwise).
// Tests use it to slow registration down and make the start-up race reproducible.
var afterConnect func(id int)

// observerID is the worker id used by the observer client; it never pushes.
const observerID = 1<<31 - 2

// workerLinks holds one worker's link proxies: one per server it talks to,
// created on first use. A delay applies to all of them, including proxies
// created later (the worker may contact a new server after the event).
type workerLinks struct {
	mu         sync.Mutex
	ms, jitter int64
	proxies    map[string]*linkProxy // by real server address
}

func (l *workerLinks) rewrite(serverAddr string) string {
	l.mu.Lock()
	defer l.mu.Unlock()
	if p := l.proxies[serverAddr]; p != nil {
		return p.Addr()
	}
	p, err := newLinkProxy(serverAddr)
	if err != nil {
		return serverAddr // cannot open a proxy port: fall back to a direct link
	}
	p.SetDelay(l.ms, l.jitter)
	l.proxies[serverAddr] = p
	return p.Addr()
}

func (l *workerLinks) set(ms, jitter int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.ms, l.jitter = ms, jitter
	for _, p := range l.proxies {
		p.SetDelay(ms, jitter)
	}
}

func (l *workerLinks) close() {
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, p := range l.proxies {
		p.Close()
	}
}

func (rs *runState) closeAll() {
	rs.mu.Lock()
	defer rs.mu.Unlock()
	for _, c := range rs.clients {
		c.Close()
	}
	for _, l := range rs.proxies {
		l.close()
	}
}

// observe samples dist(w, w*) every observer_every_ms until the run ends.
func (rs *runState) observe(ctx context.Context, observer *paramserver.Client) {
	every := time.Duration(rs.cfg.Output.ObserverEveryMs) * time.Millisecond
	if every <= 0 {
		return
	}
	tick := time.NewTicker(every)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			if d, err := Distance(ctx, observer, rs.wl, rs.cfg); err == nil {
				rs.metrics.Conv(ConvRecord{TsNs: nowNs(), Iteration: rs.progress.Min(), Dist: d, Source: "observer"})
			}
			if st, err := observer.Stats(); err == nil {
				segs := 0
				for _, sv := range st.Servers {
					segs += sv.ClockSegments
				}
				rs.metrics.Clock(ClockRecord{TsNs: nowNs(), Iteration: rs.progress.Min(), Clocks: st.Clocks, Segments: segs})
			}
		}
	}
}

// oracleApplies: the brief's closed form assumes every key is updated by all m
// workers in every iteration, which holds when each pull/push covers every key.
func (rs *runState) oracleApplies() bool {
	a := rs.cfg.Access
	return a.Mode == "dense" && a.RangeSize == rs.cfg.Model.NumKeys && rs.cfg.Gradient.Type == "target_diff"
}

// oracleHook runs on worker 0's pulls. The pull of iteration t returns the
// model after iteration t-1, so it is compared with |1 - eta*m|^(t-1) * ||w(0) - w*||.
func (rs *runState) oracleHook(t int, _ paramserver.Target, data []float64) {
	sum := 0.0
	for i, v := range data {
		d := v - rs.wl.Target[i]
		sum += d * d
	}
	m := float64(rs.cfg.Workers.Count)
	want := math.Pow(math.Abs(1-rs.cfg.Model.LearningRate*m), float64(t-1)) * norm(rs.wl.Target)
	rs.metrics.Oracle(OracleRecord{Iteration: t - 1, Measured: math.Sqrt(sum), Expected: want})
}

// Distance pulls the whole model and returns the Euclidean distance ||w - w*|| (brief 5.5).
func Distance(ctx context.Context, c *paramserver.Client, wl *Workload, cfg *Config) (float64, error) {
	model, err := pullModel(ctx, c, cfg)
	if err != nil {
		return 0, err
	}
	return distance(model, wl.Target), nil
}

func pullModel(ctx context.Context, c *paramserver.Client, cfg *Config) ([]float64, error) {
	vals, err := c.Pull(paramserver.Target{Dense: true, Begin: 0, End: cfg.Model.NumKeys}).Wait(ctx)
	if err != nil {
		return nil, err
	}
	return vals.Data, nil
}

func distance(model, target []float64) float64 {
	sum := 0.0
	for i, v := range model {
		d := v - target[i]
		sum += d * d
	}
	return math.Sqrt(sum)
}

// fixedCheckApplies: with fixed gradients the final model depends only on
// which keys each worker pushed, so it can be replayed offline - as long as
// every push is sent in full and kept: no lossy encoding, no filter, no worker
// joining or leaving mid-run, and no server killed (its range would be lost).
// Adding or removing servers gracefully is allowed: that is what it checks.
func fixedCheckApplies(cfg *Config) bool {
	if cfg.Gradient.Type != "fixed" || cfg.Optimizations.FilterThreshold > 0 || cfg.Optimizations.Precision == "f32" {
		return false
	}
	for _, e := range cfg.Scenario {
		switch e.Action {
		case "add_worker", "remove_worker", "kill_server":
			return false
		}
	}
	return true
}

// FixedExpected replays every worker's key stream offline: the model every
// push applied exactly once must equal (weights start at zero). With a
// power-of-two learning rate every sum is exact, so the comparison is bitwise.
func FixedExpected(cfg *Config) []float64 {
	width := cfg.Model.ValueWidth
	want := make([]float64, int(cfg.Model.NumKeys)*width)
	wl := NewWorkload(cfg)
	for k := 0; k < cfg.Workers.Count; k++ {
		st := wl.Stream(k)
		for it := 1; it <= cfg.Workers.Iterations; it++ {
			for _, key := range ExpandKeys(st.NextTarget()) {
				for j := 0; j < width; j++ {
					want[int(key)*width+j] -= cfg.Model.LearningRate * FixedGradient(k, it, key, j)
				}
			}
		}
	}
	return want
}

func maxAbsDiff(a, b []float64) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	m := 0.0
	for i := range a {
		m = max(m, math.Abs(a[i]-b[i]))
	}
	return m
}

func norm(xs []float64) float64 {
	sum := 0.0
	for _, x := range xs {
		sum += x * x
	}
	return math.Sqrt(sum)
}
