package harness

import (
	"context"
	"sync"
	"time"

	"dscoursework/paramserver"
)

// Progress tracks, for every worker, the highest iteration t such that the
// pushes of iterations 1..t have all completed (been acknowledged). Pushes are
// tracked contiguously because acknowledgements can arrive out of order.
type Progress struct {
	mu        sync.Mutex
	contig    []int          // per worker: all pushes 1..contig[w] are acknowledged
	completed []map[int]bool // per worker: acknowledged iterations above contig
}

func NewProgress(workers int) *Progress {
	p := &Progress{contig: make([]int, workers), completed: make([]map[int]bool, workers)}
	for i := range p.completed {
		p.completed[i] = map[int]bool{}
	}
	return p
}

func (p *Progress) Complete(worker, t int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.completed[worker][t] = true
	for p.completed[worker][p.contig[worker]+1] {
		delete(p.completed[worker], p.contig[worker]+1)
		p.contig[worker]++
	}
}

// Min is the iteration that every worker has fully completed.
func (p *Progress) Min() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	m := p.contig[0]
	for _, c := range p.contig[1:] {
		m = min(m, c)
	}
	return m
}

// worker holds everything one emulated worker needs.
type worker struct {
	id       int
	cfg      *Config
	stream   *WorkerStream
	client   *paramserver.Client
	metrics  *Metrics
	progress *Progress
	onPull   func(t int, target paramserver.Target, data []float64) // optional hook (oracle checks)
}

// run executes the loop of brief section 5.4:
//
//	for t in 1..T:
//	    K = sample_keys()
//	    wait_for_bound(t - tau - 1)      # wait for the push of that iteration
//	    W = pull(K).wait()
//	    sleep(compute time)
//	    G = gradient(W)
//	    push(K, G)                       # not waited for here
//
// The first error stops this worker and is returned; pushes already in flight
// are still waited for so that their metrics are recorded.
func (w *worker) run(ctx context.Context) error {
	T, tau := w.cfg.Workers.Iterations, w.cfg.Consistency.TauValue()
	pushes := make([]*paramserver.Task[paramserver.Ack], T+1)
	var inflight sync.WaitGroup
	defer inflight.Wait()

	for t := 1; t <= T; t++ {
		target := w.stream.NextTarget()
		keys := ExpandKeys(target)
		compute := w.stream.NextCompute() // drawn every iteration, so the stream stays aligned
		tStart := time.Now()

		// wait_for_bound(t - tau - 1): tau = 0 waits for the previous push,
		// tau = -1 (eventual) never waits.
		if j := t - tau - 1; tau >= 0 && j >= 1 {
			if _, err := pushes[j].Wait(ctx); err != nil {
				return err // the failed push itself is recorded by its own goroutine
			}
		}

		pullStart := time.Now()
		vals, err := w.client.Pull(target).Wait(ctx)
		w.metrics.Op(OpRecord{TsNs: nowNs(), Worker: w.id, Iteration: t, Op: "pull", NKeys: len(keys),
			BytesOut: keyPayload(target), BytesIn: 8 * int64(len(keys)) * int64(1+w.cfg.Model.ValueWidth),
			LatencyMs: msSince(pullStart), Status: status(err)})
		if err != nil {
			return err
		}
		staleness := max(0, (t-1)-w.progress.Min())
		if w.onPull != nil {
			w.onPull(t, target, vals.Data)
		}

		if err := sleepCtx(ctx, compute); err != nil {
			return err
		}
		grad := w.stream.Gradient(t, keys, vals.Data)

		pushStart := time.Now()
		h := w.client.Push(target, grad)
		pushes[t] = h
		inflight.Add(1)
		go func(t int) { // records the push when it is acknowledged, not when someone waits for it
			defer inflight.Done()
			_, err := h.Wait(ctx)
			w.metrics.Op(OpRecord{TsNs: nowNs(), Worker: w.id, Iteration: t, Op: "push", NKeys: len(keys),
				BytesOut: keyPayload(target) + 8*int64(len(grad)), LatencyMs: msSince(pushStart), Status: status(err)})
			if err == nil {
				w.progress.Complete(w.id, t)
				w.metrics.Iter(IterRecord{Worker: w.id, Iteration: t, TStartNs: tStart.UnixNano(),
					TEndNs: nowNs(), Staleness: staleness})
			}
		}(t)
	}
	return nil
}

// keyPayload is the size of the key description: 8 bytes per explicit key, or two bounds for a range.
func keyPayload(t paramserver.Target) int64 {
	if t.Dense {
		return 16
	}
	return 8 * int64(len(t.Keys))
}

func status(err error) string {
	if err == nil {
		return "OK"
	}
	return err.Error()
}

func sleepCtx(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
