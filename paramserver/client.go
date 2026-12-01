package paramserver

import (
    "context"
    "net"
    "net/rpc"
    "time"
)

type Client struct { rpc *rpc.Client }

func Dial(address string) (*Client, error) {
    conn, err := net.DialTimeout("tcp", address, 5*time.Second)
    if err != nil { return nil, err }
    return &Client{rpc: rpc.NewClient(conn)}, nil
}

func (c *Client) Close() error { return c.rpc.Close() }

// Task is a reusable completion handle. A Wait timeout does not cancel the RPC.
// Values returned by Wait must be treated as read-only.
type Task[T any] struct {
    done chan struct{}
    result T
    err error
}

func (t *Task[T]) Done() bool {
    select { case <-t.done: return true; default: return false }
}

func (t *Task[T]) Wait(ctx context.Context) (T, error) {
    select {
    case <-t.done: return t.result, t.err
    default:
    }
    select {
    case <-t.done: return t.result, t.err
    case <-ctx.Done(): var zero T; return zero, ctx.Err()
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
