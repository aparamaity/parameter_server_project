package paramserver

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"net"
	"net/rpc"
	"sync/atomic"
	"time"
)

// Client is the library a worker uses. It works in one of two modes:
//   - direct (Dial, DialWorker): one connection to one server that owns every key;
//   - routed (Connect): requests are split across servers by the manager's
//     ownership map, so the caller never needs to know where keys live.
type Client struct {
	rpc    *rpc.Client   // direct mode
	conn   *countingConn // direct mode; nil when built around another transport (tests)
	router *router       // routed mode
	worker uint32        // first half of every TaskID
	seq    atomic.Uint64 // second half: 1, 2, 3, ...
}

// Dial connects with a random worker id. Task ids must be unique per worker, so
// two clients must never share an id; use DialWorker to choose one explicitly.
func Dial(address string) (*Client, error) {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return DialWorker(address, binary.LittleEndian.Uint32(b[:]))
}

// DialWorker connects as the given worker id.
func DialWorker(address string, worker uint32) (*Client, error) {
	conn, err := net.DialTimeout("tcp", address, 5*time.Second)
	if err != nil {
		return nil, classify(err)
	}
	cc := &countingConn{Conn: conn}
	return &Client{rpc: rpc.NewClient(cc), conn: cc, worker: worker}, nil
}

// WorkerID is the worker half of this client's task ids.
func (c *Client) WorkerID() uint32 { return c.worker }

func (c *Client) Close() error {
	if c.router != nil {
		return c.router.close()
	}
	return c.rpc.Close()
}

// BytesSent and BytesReceived count every byte this client has written to and
// read from its server connections, including gob encoding and RPC headers.
// Traffic to the manager (control plane) is not included.
func (c *Client) BytesSent() int64 {
	if c.router != nil {
		s, _ := c.router.bytes()
		return s
	}
	if c.conn == nil {
		return 0
	}
	return c.conn.sent.Load()
}

func (c *Client) BytesReceived() int64 {
	if c.router != nil {
		_, r := c.router.bytes()
		return r
	}
	if c.conn == nil {
		return 0
	}
	return c.conn.received.Load()
}

// Leave removes this worker from the active set (routed mode), so servers stop
// waiting for it in sequential and bounded modes.
func (c *Client) Leave() error {
	if c.router == nil {
		return nil
	}
	return c.router.callManager("Manager.DeregisterWorker", WorkerArgs{Worker: c.worker})
}

// Stats returns per-server statistics, including per-range vector clock counts.
// In routed mode it asks the manager; in direct mode, the one server.
func (c *Client) Stats() (ClusterStats, error) {
	if c.router != nil {
		return c.router.stats()
	}
	var st ServerStats
	if err := c.rpc.Call("ParameterServer.Stats", struct{}{}, &st); err != nil {
		return ClusterStats{}, classify(err)
	}
	return ClusterStats{Servers: []ServerStats{st}, Clocks: st.Clocks}, nil
}

// Map returns the client's cached ownership map (routed mode only).
func (c *Client) Map() (OwnershipMap, bool) {
	if c.router == nil {
		return OwnershipMap{}, false
	}
	return c.router.snapshot(), true
}

// countingConn wraps a connection and counts bytes in each direction.
type countingConn struct {
	net.Conn
	sent, received atomic.Int64
}

func (c *countingConn) Read(p []byte) (int, error) {
	n, err := c.Conn.Read(p)
	c.received.Add(int64(n))
	return n, err
}

func (c *countingConn) Write(p []byte) (int, error) {
	n, err := c.Conn.Write(p)
	c.sent.Add(int64(n))
	return n, err
}

// Task is a reusable completion handle. A Wait timeout does not cancel the RPC.
// Values returned by Wait must be treated as read-only.
type Task[T any] struct {
	done   chan struct{}
	result T
	err    error
}

func (t *Task[T]) Done() bool {
	select {
	case <-t.done:
		return true
	default:
		return false
	}
}

// Wait blocks until the task completes or ctx ends. A context error does not
// cancel the task; calling Wait again later is legal. Task errors are *Error;
// use CodeOf to classify any error, including the context's (TIMEOUT).
func (t *Task[T]) Wait(ctx context.Context) (T, error) {
	select {
	case <-t.done:
		return t.result, t.err
	default:
	}
	select {
	case <-t.done:
		return t.result, t.err
	case <-ctx.Done():
		var zero T
		return zero, ctx.Err()
	}
}

// WaitTimeout is Wait with a time limit; it returns a TIMEOUT *Error when the limit passes.
func (t *Task[T]) WaitTimeout(d time.Duration) (T, error) {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	v, err := t.Wait(ctx)
	if err == context.DeadlineExceeded {
		return v, &Error{Code: CodeTimeout, Msg: "task not finished after " + d.String(), Err: err}
	}
	return v, err
}

func (t *Task[T]) wait() error {
	<-t.done
	return t.err
}

// submit runs a direct-mode RPC as a task.
func submit[T any](c *Client, method string, request any, deps []Waiter) *Task[T] {
	return run(deps, func() (T, error) {
		var result T
		// Only convert real errors: assigning a nil *Error to an error interface
		// would produce a non-nil interface holding a nil pointer.
		if err := c.rpc.Call(method, request, &result); err != nil {
			return result, classify(err)
		}
		return result, nil
	})
}

// run executes fn as an asynchronous task once all deps have completed.
func run[T any](deps []Waiter, fn func() (T, error)) *Task[T] {
	task := &Task[T]{done: make(chan struct{})}
	// The network send also runs in the goroutine, keeping the caller independent
	// of socket backpressure. Closing done publishes the result to all waiters.
	go func() {
		defer close(task.done)
		// A3: the request is not sent until every dependency has completed.
		// If one failed, this task fails without ever reaching the server.
		for i, d := range deps {
			if err := d.wait(); err != nil {
				task.err = &Error{Code: CodeDependencyFailed, Msg: fmt.Sprintf("dependency %d failed: %v", i, err), Err: err}
				return
			}
		}
		task.result, task.err = fn()
	}()
	return task
}

func firstOpts(opts []CallOptions) CallOptions {
	if len(opts) > 0 {
		return opts[0]
	}
	return CallOptions{}
}

func cloneTarget(t Target) Target {
	t.Keys = append([]uint64(nil), t.Keys...)
	return t
}

// Push adds gradients to the target keys. Each push gets a fresh TaskID, assigned
// when Push is called, so that a retry of the same task can be recognised.
func (c *Client) Push(target Target, gradients []float64, opts ...CallOptions) *Task[Ack] {
	o := firstOpts(opts)
	req := PushRequest{Target: cloneTarget(target), Values: append([]float64(nil), gradients...),
		Iteration: o.Iteration, Consistency: o.Consistency}
	if c.router != nil { // routed: each sub-request gets its own task id (see router.do)
		return run(o.Deps, func() (Ack, error) { return c.router.push(req) })
	}
	req.Task = TaskID{Worker: c.worker, Seq: c.seq.Add(1)}
	return submit[Ack](c, "ParameterServer.Push", req, o.Deps)
}

// Pull reads the current values of the target keys.
func (c *Client) Pull(target Target, opts ...CallOptions) *Task[Values] {
	o := firstOpts(opts)
	req := PullRequest{Target: cloneTarget(target), Worker: c.worker, Iteration: o.Iteration, Consistency: o.Consistency}
	if c.router != nil {
		return run(o.Deps, func() (Values, error) { return c.router.pull(req) })
	}
	return submit[Values](c, "ParameterServer.Pull", req, o.Deps)
}

// SetUpdater registers the server-side update rule used by all later pushes
// (in routed mode, on every server via the manager).
func (c *Client) SetUpdater(rule UpdateRule) *Task[Ack] {
	if c.router != nil {
		return run(nil, func() (Ack, error) { return Ack{}, c.router.setUpdater(rule) })
	}
	return submit[Ack](c, "ParameterServer.SetUpdater", rule, nil)
}
