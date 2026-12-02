package paramserver

import (
	"context"
	"net"
	"net/rpc"
	"sync/atomic"
	"time"
)

type Client struct {
	rpc  *rpc.Client
	conn *countingConn // nil when the client was built around another transport (tests)
}

func Dial(address string) (*Client, error) {
	conn, err := net.DialTimeout("tcp", address, 5*time.Second)
	if err != nil {
		return nil, err
	}
	cc := &countingConn{Conn: conn}
	return &Client{rpc: rpc.NewClient(cc), conn: cc}, nil
}

func (c *Client) Close() error { return c.rpc.Close() }

// BytesSent and BytesReceived count every byte this client has written to and
// read from its TCP connection, including gob encoding and RPC headers.
func (c *Client) BytesSent() int64 {
	if c.conn == nil {
		return 0
	}
	return c.conn.sent.Load()
}

func (c *Client) BytesReceived() int64 {
	if c.conn == nil {
		return 0
	}
	return c.conn.received.Load()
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

func submit[T any](c *Client, method string, request any) *Task[T] {
	task := &Task[T]{done: make(chan struct{})}
	// The network send also runs in the goroutine, keeping the caller independent
	// of socket backpressure. Closing done publishes the result to all waiters.
	go func() {
		task.err = c.rpc.Call(method, request, &task.result)
		close(task.done)
	}()
	return task
}

func cloneTarget(t Target) Target {
	t.Keys = append([]uint64(nil), t.Keys...)
	return t
}

func (c *Client) Push(target Target, gradients []float64) *Task[Ack] {
	req := PushRequest{Target: cloneTarget(target), Values: append([]float64(nil), gradients...)}
	return submit[Ack](c, "ParameterServer.Push", req)
}

func (c *Client) Pull(target Target) *Task[Values] {
	return submit[Values](c, "ParameterServer.Pull", PullRequest{Target: cloneTarget(target)})
}
