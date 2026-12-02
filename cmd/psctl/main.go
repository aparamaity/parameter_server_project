// Command psctl inspects and changes a running cluster through its manager
// (Part E, for demonstrations):
//
//	psctl [-manager addr] map           print the ownership map
//	psctl [-manager addr] stats         per-server owned ranges, keys and clocks
//	psctl [-manager addr] remove <id>   gracefully remove server <id> (Part E2)
//
// A server is added by starting another server process with -manager: it
// registers and the manager moves a range to it (Part E1).
package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"net/rpc"
	"os"
	"strconv"

	"dscoursework/paramserver"
)

func main() {
	mgrAddr := flag.String("manager", "127.0.0.1:8999", "manager address")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "usage: psctl [-manager addr] map | stats | remove <server id>\n")
	}
	flag.Parse()
	if flag.NArg() < 1 || (flag.Arg(0) != "map" && flag.Arg(0) != "stats" && flag.Arg(0) != "remove") {
		flag.Usage()
		os.Exit(2)
	}
	c, err := rpc.Dial("tcp", *mgrAddr)
	if err != nil {
		log.Fatal(err)
	}
	defer c.Close()

	switch flag.Arg(0) {
	case "map":
		var m paramserver.OwnershipMap
		if err := c.Call("Manager.GetMap", struct{}{}, &m); err != nil {
			log.Fatal(err)
		}
		fmt.Printf("map version %d (width %d)\n", m.Version, m.Width)
		for _, e := range m.Entries {
			fmt.Printf("  [%d, %s)  server %d  %s\n", e.Range.Begin, end(e.Range.End), e.Server, e.Addr)
		}
	case "stats":
		var st paramserver.ClusterStats
		if err := c.Call("Manager.Stats", struct{}{}, &st); err != nil {
			log.Fatal(err)
		}
		for i, s := range st.Servers {
			fmt.Printf("  #%d  version %d  owns %s  keys %d  clocks %d\n", i, s.Version, ranges(s.Owned), s.Keys, s.Clocks)
		}
		fmt.Printf("total logical clocks %d\n", st.Clocks)
	case "remove":
		if flag.NArg() != 2 {
			flag.Usage()
			os.Exit(2)
		}
		id, err := strconv.ParseUint(flag.Arg(1), 10, 32)
		if err != nil {
			log.Fatalf("server id: %v", err)
		}
		if err := c.Call("Manager.RemoveServer", paramserver.RemoveArgs{ID: uint32(id)}, &paramserver.Ack{}); err != nil {
			log.Fatal(err)
		}
		fmt.Printf("server %d removed; its range moved to a neighbour (the process can now be stopped)\n", id)
	default:
		flag.Usage()
		os.Exit(2)
	}
}

func end(e uint64) string {
	if e == math.MaxUint64 {
		return "max"
	}
	return strconv.FormatUint(e, 10)
}

func ranges(rs []paramserver.Range) string {
	if len(rs) == 0 {
		return "nothing"
	}
	out := ""
	for i, r := range rs {
		if i > 0 {
			out += " "
		}
		out += fmt.Sprintf("[%d, %s)", r.Begin, end(r.End))
	}
	return out
}
