// Command harness runs one experiment described by a JSON config file.
//
//	go run ./cmd/harness -config configs/x1_sequential_dense.json
//
// By default it launches the server as a separate process (build it first with
// scripts/build.sh). With -addr it uses a server that is already running.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"dscoursework/harness"
)

func main() {
	configPath := flag.String("config", "", "experiment config (JSON)")
	binDir := flag.String("bin", "bin", "directory containing the built server binary")
	addr := flag.String("addr", "", "use an already-running server at this address instead of launching one")
	outDir := flag.String("out", "", "override output.dir from the config")
	flag.Parse()
	if *configPath == "" {
		flag.Usage()
		os.Exit(2)
	}
	cfg, err := harness.LoadConfig(*configPath)
	if err != nil {
		log.Fatal(err)
	}
	if *outDir != "" {
		cfg.Output.Dir = *outDir
	}
	if cfg.Cluster.Servers != 1 {
		log.Fatalf("cluster.servers = %d: only 1 server is supported until Part C (distribution)", cfg.Cluster.Servers)
	}

	target := *addr
	var ctl harness.Control
	if target == "" {
		cluster, err := harness.StartCluster(*binDir, 1, cfg.Model.ValueWidth, cfg.Model.LearningRate,
			filepath.Join(cfg.Output.Dir, "logs"))
		if err != nil {
			log.Fatal(err)
		}
		defer cluster.Stop()
		target, ctl = cluster.Addr(0), cluster
	} else {
		log.Printf("using existing server %s: make sure its -width and -rate match the config; kill_server events are disabled", target)
	}

	summary, runErr := harness.Run(context.Background(), cfg, target, ctl)
	if summary != nil {
		js, _ := json.MarshalIndent(summary, "", "  ")
		fmt.Println(string(js))
		fmt.Printf("results written to %s\n", cfg.Output.Dir)
	}
	if runErr != nil {
		log.Fatalf("run finished with errors: %v", runErr)
	}
}
