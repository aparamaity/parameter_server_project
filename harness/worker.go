package harness

import (
	"context"
	"sync"
	"time"

	"dscoursework/paramserver"
)

// Progress tracks, for every *active* worker, the highest iteration t such that
// the pushes of all its iterations up to t have been acknowledged. Pushes are
// tracked contiguously because acknowledgements can arrive out of order.
// Workers can join (Add) and be killed (Remove) during a run.
type Progress struct {
	mu        sync.Mutex
	contig    map[int]int          // worker -> all pushes up to contig[w] acknowledged
	completed map[int]map[int]bool // worker -> acknowledged iterations above contig
}

func NewProgress() *Progress {
	return &Progress{contig: map[int]int{}, completed: map[int]map[int]bool{}}
}

// Add registers a worker whose first iteration is start (so start-1 counts as done).
func (p *Progress) Add(worker, start int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.contig[worker] = start - 1
	p.completed[worker] = map[int]bool{}
}

// Remove forgets a worker (killed), so it no longer holds back Min.
func (p *Progress) Remove(worker int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.contig, worker)
	delete(p.completed, worker)
}

func (p *Progress) Complete(worker, t int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	done, ok := p.completed[worker]
	if !ok {
		return // worker was removed
	}
	done[t] = true
	for done[p.contig[worker]+1] {
		delete(done, p.contig[worker]+1)
		p.contig[worker]++
	}
}

// Min is the iteration every active worker has fully completed: the progress
// of the slowest worker (brief 5.6 iteration triggers). 0 if no worker is active.
func (p *Progress) Min() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	first, m := true, 0
	for _, c := range p.contig {
		if first || c < m {
			m, first = c, false
		}
	}
	return m
}

// worker holds everything one emulated worker needs.
type worker struct {
	id         int
	start      int // first iteration (1, or the current iteration for a worker added mid-run)
	cfg        *Config
	stream     *WorkerStream
	client     *paramserver.Client
	metrics    *Metrics
	progress   *Progress
	onPull     func(t int, target paramserver.Target, data []float64) // optional hook (oracle checks)
	beforeIter func()                                                 // optional hook, called at the start of every iteration (scenario triggers)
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

	for t := max(w.start, 1); t <= T; t++ {
		if w.beforeIter != nil {
			w.beforeIter()
		}
		if err := ctx.Err(); err != nil {
			return err // killed by a scenario event (or the run was cancelled)
		}
		target := w.stream.NextTarget()
		keys := ExpandKeys(target)
		compute := w.stream.NextCompute() // drawn every iteration, so the stream stays aligned
		tStart := time.Now()

		// wait_for_bound(t - tau - 1): tau = 0 waits for the previous push,
		// tau = -1 (eventual) never waits.
		if j := t - tau - 1; tau >= 0 && j >= max(w.start, 1) {
			if _, err := pushes[j].Wait(ctx); err != nil {
				return err // the failed push itself is recorded by its own goroutine
			}
		}

		opts := paramserver.CallOptions{Iteration: uint64(t), Consistency: w.cfg.Consistency.Option()}
		pullStart := time.Now()
		hp := w.client.Pull(target, opts)
		vals, err := hp.Wait(ctx)
		w.metrics.Op(OpRecord{TsNs: nowNs(), Worker: w.id, Iteration: t, Op: "pull", NKeys: len(keys),
			BytesOut: keyPayload(target), BytesIn: 8 * int64(len(keys)) * int64(1+w.cfg.Model.ValueWidth),
			LatencyMs: msSince(pullStart), Status: status(err), Retries: vals.Retries})
		if err != nil {
			return err
		}
		// Staleness = current iteration minus the iteration of the freshest data
		// every worker is known to be included in. Prefer the servers' own
		// progress clock (C4); fall back to the harness's view when absent.
		staleness := max(0, (t-1)-w.progress.Min())
		if vals.HasProgress {
			staleness = max(0, (t-1)-int(vals.Progress))
		}
		if w.onPull != nil {
			w.onPull(t, target, vals.Data)
		}

		if err := sleepCtx(ctx, compute); err != nil {
			return err
		}
		grad := w.stream.Gradient(t, keys, vals.Data)

		pushStart := time.Now()
		opts.Deps = []paramserver.Waiter{hp} // brief 5.4: push(K, G, iteration=t, deps=[hp])
		h := w.client.Push(target, grad, opts)
		pushes[t] = h
		inflight.Add(1)
		go func(t int) { // records the push when it is acknowledged, not when someone waits for it
			defer inflight.Done()
			ack, err := h.Wait(ctx)
			w.metrics.Op(OpRecord{TsNs: nowNs(), Worker: w.id, Iteration: t, Op: "push", NKeys: len(keys),
				BytesOut: keyPayload(target) + 8*int64(len(grad)), LatencyMs: msSince(pushStart), Status: status(err),
				Dropped: ack.Dropped, Retries: ack.Retries})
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
