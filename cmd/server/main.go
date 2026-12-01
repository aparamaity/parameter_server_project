package main

import (
    "flag"
    "log"
    "net"
    "net/rpc"

    "dscoursework/paramserver"
)

func main() {
    address := flag.String("addr", "127.0.0.1:9000", "listen address")
    width := flag.Int("width", 1, "values per key")
    rate := flag.Float64("rate", 0.1, "SGD learning rate")
    flag.Parse()
    store, err := paramserver.NewStore(*width, *rate)
    if err != nil { log.Fatal(err) }
    server := rpc.NewServer()
    if err := server.RegisterName("ParameterServer", store); err != nil { log.Fatal(err) }
    listener, err := net.Listen("tcp", *address)
    if err != nil { log.Fatal(err) }
    defer listener.Close()
    log.Printf("parameter server listening on %s (width=%d, rate=%g)", listener.Addr(), *width, *rate)
    for {
        conn, err := listener.Accept()
        if err != nil { log.Fatal(err) }
        go server.ServeConn(conn)
    }
}
