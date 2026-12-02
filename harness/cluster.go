package harness

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"
)

// Cluster launches parameter-server nodes as separate OS processes, as the
// brief's ground rules require ("start, kill and add nodes from scripts").
// In Part B there is exactly one server; Part C adds a manager and more servers.
type Cluster struct {
	procs []*exec.Cmd
	addrs []string
	logs  []*os.File
}

// StartCluster starts n server processes from binDir/server, writes each node's
// log to logDir/server-<i>.log, and waits until every node accepts connections.
func StartCluster(binDir string, n, width int, rate float64, logDir string) (*Cluster, error) {
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return nil, err
	}
	c := &Cluster{}
	for i := 0; i < n; i++ {
		addr, err := freeAddr()
		if err != nil {
			c.Stop()
			return nil, err
		}
		log, err := os.Create(filepath.Join(logDir, fmt.Sprintf("server-%d.log", i)))
		if err != nil {
			c.Stop()
			return nil, err
		}
		cmd := exec.Command(filepath.Join(binDir, "server"), "-addr", addr,
			"-width", strconv.Itoa(width), "-rate", strconv.FormatFloat(rate, 'g', -1, 64))
		cmd.Stdout, cmd.Stderr = log, log
		if err := cmd.Start(); err != nil {
			log.Close()
			c.Stop()
			return nil, fmt.Errorf("start server %d (did you run scripts/build.sh?): %w", i, err)
		}
		c.procs, c.addrs, c.logs = append(c.procs, cmd), append(c.addrs, addr), append(c.logs, log)
		if err := waitListening(addr, 5*time.Second); err != nil {
			c.Stop()
			return nil, fmt.Errorf("server %d: %w", i, err)
		}
	}
	return c, nil
}

func (c *Cluster) Addr(i int) string { return c.addrs[i] }

// Kill terminates node i abruptly (SIGKILL), as the scenario action kill_server requires.
func (c *Cluster) Kill(i int) error {
	if i < 0 || i >= len(c.procs) {
		return fmt.Errorf("no server %d", i)
	}
	return c.procs[i].Process.Kill()
}

// KillServer implements Control for the scenario engine.
func (c *Cluster) KillServer(i int) error { return c.Kill(i) }

// Stop kills every node and closes the log files.
func (c *Cluster) Stop() {
	for _, p := range c.procs {
		_ = p.Process.Kill()
		_ = p.Wait()
	}
	for _, l := range c.logs {
		_ = l.Close()
	}
}

// freeAddr asks the OS for an unused local port. Another process could take it
// before the server binds it; that race is unlikely on a development machine.
func freeAddr() (string, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	defer l.Close()
	return l.Addr().String(), nil
}

func waitListening(addr string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for {
		conn, err := net.DialTimeout("tcp", addr, 200*time.Millisecond)
		if err == nil {
			return conn.Close()
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("not listening on %s after %v: %w", addr, timeout, err)
		}
		time.Sleep(50 * time.Millisecond)
	}
}
