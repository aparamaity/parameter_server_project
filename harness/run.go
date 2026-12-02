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

// Run executes one experiment against a parameter server already listening at
// addr, then writes all metric files into cfg.Output.Dir (unless it is empty).
//
// Every worker gets its own client connection, so one worker's traffic never
// queues behind another's on the same socket. A separate observer client
// periodically pulls the whole model to measure convergence (brief 5.1).
func Run(ctx context.Context, cfg *Config, addr string) (*Summary, error) {
	wl := NewWorkload(cfg)
	m := &Metrics{}
	progress := NewProgress(cfg.Workers.Count)

	workers := make([]*worker, cfg.Workers.Count)
	for i := range workers {
		c, err := paramserver.Dial(addr)
		if err != nil {
			return nil, fmt.Errorf("worker %d: %w", i, err)
		}
		defer c.Close()
		workers[i] = &worker{id: i, cfg: cfg, stream: wl.Stream(i), client: c, metrics: m, progress: progress}
	}
	observer, err := paramserver.Dial(addr)
	if err != nil {
		return nil, fmt.Errorf("observer: %w", err)
	}
	defer observer.Close()

	start := time.Now()
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	// Observer: samples dist(w, w*) every observer_every_ms until the workers finish.
	obsDone := make(chan struct{})
	go func() {
		defer close(obsDone)
		every := time.Duration(cfg.Output.ObserverEveryMs) * time.Millisecond
		if every <= 0 {
			return
		}
		tick := time.NewTicker(every)
		defer tick.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-tick.C:
				if d, err := Distance(runCtx, observer, wl, cfg); err == nil {
					m.Conv(ConvRecord{TsNs: nowNs(), Iteration: progress.Min(), Dist: d, Source: "observer"})
				}
			}
		}
	}()

	var wg sync.WaitGroup
	errs := make([]error, len(workers))
	for i, w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs[i] = w.run(runCtx)
		}()
	}
	wg.Wait()
	duration := time.Since(start)
	cancel()
	<-obsDone

	s := &Summary{
		Experiment: cfg.Experiment, Seed: cfg.Seed, Servers: cfg.Cluster.Servers,
		Workers: cfg.Workers.Count, Iterations: cfg.Workers.Iterations,
		Consistency: cfg.Consistency.Mode, Tau: cfg.Consistency.TauValue(),
		DurationS: duration.Seconds(), InitialDistance: norm(wl.Target),
	}
	for _, w := range workers {
		s.WireBytesSent += w.client.BytesSent()
		s.WireBytesReceived += w.client.BytesReceived()
	}
	if d, err := Distance(ctx, observer, wl, cfg); err == nil {
		s.FinalDistance = d
		m.Conv(ConvRecord{TsNs: nowNs(), Iteration: progress.Min(), Dist: d, Source: "final"})
	}
	m.Summarise(s)
	if cfg.Output.Dir != "" {
		if err := m.WriteFiles(cfg.Output.Dir, s); err != nil {
			return s, err
		}
	}
	return s, errors.Join(errs...)
}

// Distance pulls the whole model and returns the Euclidean distance ||w - w*|| (brief 5.5).
func Distance(ctx context.Context, c *paramserver.Client, wl *Workload, cfg *Config) (float64, error) {
	vals, err := c.Pull(paramserver.Target{Dense: true, Begin: 0, End: cfg.Model.NumKeys}).Wait(ctx)
	if err != nil {
		return 0, err
	}
	sum := 0.0
	for i, v := range vals.Data {
		d := v - wl.Target[i]
		sum += d * d
	}
	return math.Sqrt(sum), nil
}

func norm(xs []float64) float64 {
	sum := 0.0
	for _, x := range xs {
		sum += x * x
	}
	return math.Sqrt(sum)
}
