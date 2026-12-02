package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"time"
)

// Control is what the scenario engine needs from the cluster launcher.
// *Cluster implements it; tests can supply a fake.
type Control interface {
	KillServer(i int) error
	AddServer() (int, error)  // a new server joins the running cluster (Part E1)
	RemoveServer(i int) error // graceful removal (Part E2)
}

// delayArgs are the arguments of delay_link. The only link the harness can
// shape is worker -> server, so a link is named by its worker (-1 = all workers).
type delayArgs struct {
	Worker   *int  `json:"worker"`
	Ms       int64 `json:"ms"`
	JitterMs int64 `json:"jitter_ms"`
}

type countArgs struct {
	Count int `json:"count"`
}

// unsupported lists brief 5.6 actions that need parts of the system that do
// not exist yet. They are recorded in events.csv rather than silently ignored.
var unsupported = map[string]string{
	"drop_link": "unsupported: message loss needs retries and idempotence (Part F)",
	"partition": "unsupported: needs failure handling (Part F)",
}

// pollScenario fires every pending event whose trigger is met: wall-clock
// seconds since the start of the run, or the iteration of the slowest active
// worker. Workers call it at the start of every iteration (so iteration
// triggers are exact) and a ticker calls it every millisecond (so time
// triggers fire even while workers are blocked).
func (rs *runState) pollScenario() {
	rs.scMu.Lock()
	defer rs.scMu.Unlock()
	if rs.scEnded {
		return
	}
	rest := rs.scPending[:0]
	for _, e := range rs.scPending {
		if rs.triggered(e.At) {
			rs.fire(e)
		} else {
			rest = append(rest, e)
		}
	}
	rs.scPending = rest
}

// runScenarioTicker drives time-based triggers until the run ends, then logs
// events whose trigger was never reached.
func (rs *runState) runScenarioTicker(ctx context.Context) {
	tick := time.NewTicker(time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			rs.scMu.Lock()
			rs.scEnded = true
			for _, e := range rs.scPending {
				rs.metrics.Event(EventRecord{TsNs: nowNs(), Action: e.Action, Args: argString(e), Outcome: "not fired: run ended before trigger"})
			}
			rs.scPending = nil
			rs.scMu.Unlock()
			return
		case <-tick.C:
			rs.pollScenario()
		}
	}
}

func (rs *runState) triggered(at Trigger) bool {
	if at.TimeS != nil {
		return time.Since(rs.start).Seconds() >= *at.TimeS
	}
	return rs.progress.Min() >= *at.Iteration
}

func (rs *runState) fire(e EventConfig) {
	ts := nowNs()
	outcome := "ok"
	switch e.Action {
	case "add_server", "remove_server":
		// Cluster changes take a while (a range transfer); run them in the
		// background so the worker whose iteration fired the event is not held
		// up. The event is recorded with the time it started.
		if rs.ctl == nil {
			outcome = "error: no cluster control (cluster not launched by the harness)"
			break
		}
		rs.actions.Add(1)
		go func() {
			defer rs.actions.Done()
			rs.metrics.Event(EventRecord{TsNs: ts, Action: e.Action, Args: argString(e), Outcome: rs.clusterChange(e)})
		}()
		return
	case "kill_server":
		if rs.ctl == nil {
			outcome = "error: no cluster control (server not launched by the harness)"
		} else if err := rs.ctl.KillServer(e.Target); err != nil {
			outcome = "error: " + err.Error()
		}
	case "kill_worker":
		if err := rs.killWorker(e.Target); err != nil {
			outcome = "error: " + err.Error()
		}
	case "add_worker":
		a := countArgs{Count: 1}
		if err := decodeArgs(e, &a); err != nil {
			outcome = "error: " + err.Error()
			break
		}
		ids, err := rs.addWorkers(a.Count)
		outcome = fmt.Sprintf("ok: started workers %v at iteration %d", ids, rs.progress.Min()+1)
		if err != nil {
			outcome = "error: " + err.Error()
		}
	case "delay_link":
		var a delayArgs
		if err := decodeArgs(e, &a); err != nil {
			outcome = "error: " + err.Error()
			break
		}
		w := -1
		if a.Worker != nil {
			w = *a.Worker
		}
		if err := rs.setDelay(w, a.Ms, a.JitterMs); err != nil {
			outcome = "error: " + err.Error()
		}
	default:
		if msg, ok := unsupported[e.Action]; ok {
			outcome = msg
		} else {
			outcome = "error: unknown action"
		}
	}
	rs.metrics.Event(EventRecord{TsNs: ts, Action: e.Action, Args: argString(e), Outcome: outcome})
}

// clusterChange performs add_server (args.count, default 1) or remove_server (target).
func (rs *runState) clusterChange(e EventConfig) string {
	start := time.Now()
	if e.Action == "remove_server" {
		if err := rs.ctl.RemoveServer(e.Target); err != nil {
			return "error: " + err.Error()
		}
		return fmt.Sprintf("ok: server %d removed after %.0f ms", e.Target, msSince(start))
	}
	a := countArgs{Count: 1}
	if err := decodeArgs(e, &a); err != nil {
		return "error: " + err.Error()
	}
	var ids []int
	for i := 0; i < a.Count; i++ {
		id, err := rs.ctl.AddServer()
		if err != nil {
			return fmt.Sprintf("error after adding %v: %v", ids, err)
		}
		ids = append(ids, id)
	}
	return fmt.Sprintf("ok: servers %v joined after %.0f ms", ids, msSince(start))
}

func decodeArgs(e EventConfig, v any) error {
	if len(e.Args) == 0 {
		return nil
	}
	return json.Unmarshal(e.Args, v)
}

func argString(e EventConfig) string {
	s := fmt.Sprintf("target=%d", e.Target)
	if len(e.Args) > 0 {
		var buf bytes.Buffer
		if json.Compact(&buf, e.Args) == nil {
			s += " args=" + buf.String()
		} else {
			s += " args=" + string(e.Args)
		}
	}
	return s
}
