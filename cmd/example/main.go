package main

import (
    "context"
    "flag"
    "fmt"
    "log"
    "time"

    "dscoursework/paramserver"
)

func main() {
    address := flag.String("addr", "127.0.0.1:9000", "server address")
    flag.Parse()
    client, err := paramserver.Dial(*address)
    if err != nil { log.Fatal(err) }
    defer client.Close()
    ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
    defer cancel()
    target := paramserver.Target{Keys: []uint64{42}}
    before, err := client.Pull(target).Wait(ctx)
    if err != nil { log.Fatal(err) }
    update := client.Push(target, []float64{2})
    fmt.Println("Push submitted; its handle is available before completion.")
    if _, err := update.Wait(ctx); err != nil { log.Fatal(err) }
    after, err := client.Pull(target).Wait(ctx)
    if err != nil { log.Fatal(err) }
    fmt.Printf("key 42: %g -> %g (default rate: expected change -0.2)\n", before.Data[0], after.Data[0])
}
