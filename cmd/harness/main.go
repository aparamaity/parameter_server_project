// Command harness runs one experiment described by a JSON config file.
//
//	go run ./cmd/harness -config configs/x1_sequential_dense.json
//
// By default it launches a manager and cluster.servers servers as separate
// processes (build them first with scripts/build.sh). With -addr it uses a
// cluster that is already running, given its manager's address.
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
	addr := flag.String("addr", "", "use an already-running cluster whose manager is at this address instead of launching one")
	outDir := flag.String("out", "", "override output.dir from the config")
	servers := flag.Int("servers", 0, "override cluster.servers from the config (for scaling sweeps)")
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
	if *servers > 0 {
		cfg.Cluster.Servers = *servers
	}
	target := *addr
	var ctl harness.Control
	if target == "" {
		cluster, err := harness.StartCluster(*binDir, cfg.Cluster.Servers, cfg.Model.NumKeys, cfg.Model.ValueWidth,
			cfg.Model.LearningRate, filepath.Join(cfg.Output.Dir, "logs"))
		if err != nil {
			log.Fatal(err)
		}
		defer cluster.Stop()
		target, ctl = cluster.ManagerAddr(), cluster
	} else {
		log.Printf("using existing manager %s: make sure its -width and -rate match the config; kill_server events are disabled", target)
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
