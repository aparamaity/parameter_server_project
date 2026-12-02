package harness

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"

	"dscoursework/paramserver"
)

// Cluster launches a manager and parameter servers as separate OS processes, as
// the brief's ground rules require ("start, kill and add nodes from scripts").
type Cluster struct {
	managerAddr string
	manager     *exec.Cmd
	servers     map[string]*exec.Cmd // by listen address
	byID        map[uint32]string    // server id (from the ownership map) -> address
	logs        []*os.File
}

// StartCluster starts a manager and n servers from binDir, writes each node's
// log into logDir, and waits until the manager has published the ownership map.
func StartCluster(binDir string, n int, numKeys uint64, width int, rate float64, logDir string) (*Cluster, error) {
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return nil, err
	}
	c := &Cluster{servers: map[string]*exec.Cmd{}, byID: map[uint32]string{}}
	maddr, err := freeAddr()
	if err != nil {
		return nil, err
	}
	c.managerAddr = maddr
	c.manager, err = c.start(binDir, "manager", filepath.Join(logDir, "manager.log"), "-addr", maddr,
		"-servers", strconv.Itoa(n), "-keys", strconv.FormatUint(numKeys, 10),
		"-width", strconv.Itoa(width), "-rate", strconv.FormatFloat(rate, 'g', -1, 64))
	if err != nil {
		return nil, err
	}
	if err := waitListening(maddr, 5*time.Second); err != nil {
		c.Stop()
		return nil, fmt.Errorf("manager: %w", err)
	}
	for i := 0; i < n; i++ {
		addr, err := freeAddr()
		if err != nil {
			c.Stop()
			return nil, err
		}
		cmd, err := c.start(binDir, "server", filepath.Join(logDir, fmt.Sprintf("server-%d.log", i)),
			"-addr", addr, "-manager", maddr)
		if err != nil {
			c.Stop()
			return nil, err
		}
		c.servers[addr] = cmd
	}
	// Server ids follow registration order, which may differ from launch order,
	// so read them from the published map.
	probe, err := paramserver.Connect(maddr, 1<<31-1, paramserver.ConnectOptions{ReadyTimeout: 15 * time.Second})
	if err != nil {
		c.Stop()
		return nil, fmt.Errorf("cluster did not become ready: %w", err)
	}
	m, _ := probe.Map()
	probe.Close()
	for _, e := range m.Entries {
		c.byID[e.Server] = e.Addr
	}
	return c, nil
}

func (c *Cluster) start(binDir, name, logPath string, args ...string) (*exec.Cmd, error) {
	log, err := os.Create(logPath)
	if err != nil {
		return nil, err
	}
	c.logs = append(c.logs, log)
	cmd := exec.Command(filepath.Join(binDir, name), args...)
	cmd.Stdout, cmd.Stderr = log, log
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start %s (did you run scripts/build.sh?): %w", name, err)
	}
	return cmd, nil
}

// ManagerAddr is what clients connect to.
func (c *Cluster) ManagerAddr() string { return c.managerAddr }

// KillServer terminates server id abruptly (SIGKILL), as the scenario action
// kill_server requires. It implements Control for the scenario engine.
func (c *Cluster) KillServer(id int) error {
	addr, ok := c.byID[uint32(id)]
	if !ok {
		return fmt.Errorf("no server %d", id)
	}
	return c.servers[addr].Process.Kill()
}

// Stop kills every node and closes the log files.
func (c *Cluster) Stop() {
	for _, p := range c.servers {
		_ = p.Process.Kill()
		_ = p.Wait()
	}
	if c.manager != nil {
		_ = c.manager.Process.Kill()
		_ = c.manager.Wait()
	}
	for _, l := range c.logs {
		_ = l.Close()
	}
}

// freeAddr asks the OS for an unused local port. Another process could take it
// before the node binds it; that race is unlikely on a development machine.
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
