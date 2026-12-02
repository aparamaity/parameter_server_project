package main

import (
	"flag"
	"log"
	"net"
	"net/rpc"
	"time"

	"dscoursework/paramserver"
)

func main() {
	address := flag.String("addr", "127.0.0.1:9000", "listen address")
	width := flag.Int("width", 1, "values per key")
	rate := flag.Float64("rate", 0.1, "SGD learning rate")
	manager := flag.String("manager", "", "manager address; if set, register there and serve only the ranges it assigns (width and rate then come from the manager)")
	flag.Parse()
	store, err := paramserver.NewStore(*width, *rate)
	if err != nil {
		log.Fatal(err)
	}
	server := rpc.NewServer()
	if err := server.RegisterName("ParameterServer", store); err != nil {
		log.Fatal(err)
	}
	listener, err := net.Listen("tcp", *address)
	if err != nil {
		log.Fatal(err)
	}
	defer listener.Close()
	log.Printf("parameter server listening on %s (width=%d, rate=%g)", listener.Addr(), *width, *rate)
	if *manager != "" {
		go func() { // register once the listener is open, so the manager can call back
			id, err := paramserver.RegisterWithManager(*manager, listener.Addr().String(), 30*time.Second)
			if err != nil {
				log.Fatalf("register with manager %s: %v", *manager, err)
			}
			log.Printf("registered with manager %s as server %d", *manager, id)
		}()
	}
	for {
		conn, err := listener.Accept()
		if err != nil {
			log.Fatal(err)
		}
		go server.ServeConn(conn)
	}
}
