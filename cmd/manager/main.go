// Command manager runs the server manager (Part C2): it waits for -servers
// parameter servers to register, splits [0, -keys) into contiguous ranges,
// assigns one to each server and publishes the ownership map to clients.
package main

import (
	"flag"
	"log"
	"net"

	"dscoursework/paramserver"
)

func main() {
	address := flag.String("addr", "127.0.0.1:8999", "listen address")
	servers := flag.Int("servers", 1, "number of servers to wait for before assigning ranges")
	keys := flag.Uint64("keys", 1_000_000, "size of the key space [0, keys) to split evenly; keys above it belong to the last server")
	width := flag.Int("width", 1, "values per key")
	rate := flag.Float64("rate", 0.1, "SGD learning rate")
	flag.Parse()
	mgr, err := paramserver.NewManager(*servers, *keys, *width, paramserver.SGD(*rate))
	if err != nil {
		log.Fatal(err)
	}
	l, err := net.Listen("tcp", *address)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("manager listening on %s, waiting for %d servers (keys=%d, width=%d, rate=%g)", l.Addr(), *servers, *keys, *width, *rate)
	log.Fatal(paramserver.ServeManager(l, mgr))
}
