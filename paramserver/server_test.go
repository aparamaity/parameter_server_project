package paramserver

import (
    "context"
    "net"
    "net/rpc"
    "reflect"
    "strings"
    "sync"
    "testing"
    "time"
)

func testClient(t *testing.T, width int) *Client {
    t.Helper()
    store, err := NewStore(width, 1)
    if err != nil { t.Fatal(err) }
    server := rpc.NewServer()
    if err := server.RegisterName("ParameterServer", store); err != nil { t.Fatal(err) }
    a, b := net.Pipe()
    go server.ServeConn(a)
    client := &Client{rpc: rpc.NewClient(b)}
    t.Cleanup(func() { client.Close(); a.Close() })
    return client
}

func testContext(t *testing.T) context.Context {
    t.Helper()
    ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
    t.Cleanup(cancel)
    return ctx
}

func TestConcurrentPushes(t *testing.T) {
    c, ctx := testClient(t, 1), testContext(t)
    target := Target{Keys: []uint64{42}}
    var wg sync.WaitGroup
    for i := 0; i < 100; i++ {
        wg.Add(1)
        go func() {
            defer wg.Done()
            if _, err := c.Push(target, []float64{2}).Wait(ctx); err != nil { t.Error(err) }
        }()
    }
    wg.Wait()
    got, err := c.Pull(target).Wait(ctx)
    if err != nil { t.Fatal(err) }
    if got.Data[0] != -200 { t.Fatalf("got %v; want -200", got.Data) }
}

func TestVectorsRangesAndMissingKeys(t *testing.T) {
    c, ctx := testClient(t, 2), testContext(t)
    target := Target{Dense: true, Begin: 10, End: 12}
    if _, err := c.Push(target, []float64{1, 2, 3, 4}).Wait(ctx); err != nil { t.Fatal(err) }
    dense, err := c.Pull(target).Wait(ctx)
    if err != nil { t.Fatal(err) }
    sparse, err := c.Pull(Target{Keys: []uint64{10, 11}}).Wait(ctx)
    if err != nil { t.Fatal(err) }
    if !reflect.DeepEqual(dense, sparse) || !reflect.DeepEqual(dense.Data, []float64{-1,-2,-3,-4}) {
        t.Fatalf("unexpected dense=%v sparse=%v", dense, sparse)
    }
    missing, err := c.Pull(Target{Keys: []uint64{99}}).Wait(ctx)
    if err != nil || !reflect.DeepEqual(missing.Data, []float64{0,0}) { t.Fatalf("%v %v", missing, err) }
}

func TestInvalidPushDoesNotMutate(t *testing.T) {
    c, ctx := testClient(t, 1), testContext(t)
    target := Target{Keys: []uint64{1,2}}
    _, err := c.Push(target, []float64{3}).Wait(ctx)
    if err == nil || !strings.Contains(err.Error(), "INVALID_ARGUMENT") { t.Fatalf("got %v", err) }
    got, err := c.Pull(target).Wait(ctx)
    if err != nil || !reflect.DeepEqual(got.Data, []float64{0,0}) { t.Fatalf("%v %v", got, err) }
    if _, err := c.Push(Target{Keys: []uint64{1,1}}, []float64{2,2}).Wait(ctx); err == nil { t.Fatal("duplicate keys accepted") }
}

func TestWaitTimeoutCanBeRetried(t *testing.T) {
    task := &Task[int]{done: make(chan struct{})}
    ctx, cancel := context.WithCancel(context.Background())
    cancel()
    if _, err := task.Wait(ctx); err != context.Canceled { t.Fatalf("got %v", err) }
    if task.Done() { t.Fatal("unfinished task reported done") }
    task.result = 42
    close(task.done)
    got, err := task.Wait(context.Background())
    if err != nil || got != 42 || !task.Done() { t.Fatalf("got %d, %v", got, err) }
}

func TestEmptyTargets(t *testing.T) {
    c, ctx := testClient(t, 1), testContext(t)
    for _, target := range []Target{{}, {Dense:true, Begin:5, End:5}} {
        if _, err := c.Push(target, nil).Wait(ctx); err != nil { t.Fatal(err) }
        got, err := c.Pull(target).Wait(ctx)
        if err != nil || len(got.Data) != 0 { t.Fatalf("%v %v", got, err) }
    }
}
