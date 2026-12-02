package paramserver

import (
	"net"
	"net/rpc"
	"time"
)

// ServeStore answers RPCs for a store on l until l is closed.
func ServeStore(l net.Listener, s *Store) error {
	srv := rpc.NewServer()
	if err := srv.RegisterName("ParameterServer", s); err != nil {
		return err
	}
	return acceptLoop(l, srv)
}

// ServeManager answers RPCs for a manager on l until l is closed.
func ServeManager(l net.Listener, m *Manager) error {
	srv := rpc.NewServer()
	if err := srv.RegisterName("Manager", m); err != nil {
		return err
	}
	return acceptLoop(l, srv)
}

func acceptLoop(l net.Listener, srv *rpc.Server) error {
	for {
		conn, err := l.Accept()
		if err != nil {
			return err
		}
		go srv.ServeConn(conn)
	}
}

// RegisterWithManager announces a server listening on addr to the manager,
// retrying until the manager is reachable or the timeout passes.
func RegisterWithManager(managerAddr, addr string, timeout time.Duration) (uint32, error) {
	deadline := time.Now().Add(timeout)
	for {
		c, err := rpc.Dial("tcp", managerAddr)
		if err == nil {
			var reply RegisterReply
			err = c.Call("Manager.Register", RegisterArgs{Addr: addr}, &reply)
			c.Close()
			if err == nil {
				return reply.ID, nil
			}
		}
		if time.Now().After(deadline) {
			return 0, classify(err)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// LocalCluster is a manager and n servers running inside the current process,
// on loopback TCP ports. Tests use it; real experiments use separate processes.
type LocalCluster struct {
	ManagerAddr string
	Manager     *Manager
	Stores      []*Store // indexed by server id
	ServerAddrs []string // indexed by server id
	listeners   []net.Listener
	width       int
	rule        UpdateRule
}

// StartLocalCluster starts a manager and n servers and waits until the
// ownership map is published.
func StartLocalCluster(n int, numKeys uint64, width int, rule UpdateRule) (*LocalCluster, error) {
	mgr, err := NewManager(n, numKeys, width, rule)
	if err != nil {
		return nil, err
	}
	lc := &LocalCluster{Manager: mgr, width: width, rule: rule}
	ml, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	lc.listeners = append(lc.listeners, ml)
	lc.ManagerAddr = ml.Addr().String()
	go ServeManager(ml, mgr)
	for i := 0; i < n; i++ {
		store, err := NewStore(width, rule.LearningRate)
		if err != nil {
			lc.Close()
			return nil, err
		}
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			lc.Close()
			return nil, err
		}
		lc.listeners = append(lc.listeners, l)
		lc.Stores, lc.ServerAddrs = append(lc.Stores, store), append(lc.ServerAddrs, l.Addr().String())
		go ServeStore(l, store)
		if _, err := RegisterWithManager(lc.ManagerAddr, l.Addr().String(), 5*time.Second); err != nil {
			lc.Close()
			return nil, err
		}
	}
	select {
	case <-mgr.ready:
		return lc, nil
	case <-time.After(10 * time.Second):
		lc.Close()
		return nil, errorf(CodeTimeout, "ownership map not published")
	}
}

// AddServer starts one more server, registers it while the cluster runs, and
// waits until the manager has handed it a range and published the new map
// (Part E1). It returns the new server's id.
func (lc *LocalCluster) AddServer() (uint32, error) {
	store, err := NewStore(lc.width, lc.rule.LearningRate)
	if err != nil {
		return 0, err
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	lc.listeners = append(lc.listeners, l)
	go ServeStore(l, store)
	id, err := RegisterWithManager(lc.ManagerAddr, l.Addr().String(), 5*time.Second)
	if err != nil {
		return 0, err
	}
	for int(id) >= len(lc.Stores) {
		lc.Stores, lc.ServerAddrs = append(lc.Stores, nil), append(lc.ServerAddrs, "")
	}
	lc.Stores[id], lc.ServerAddrs[id] = store, l.Addr().String()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		var m OwnershipMap
		if err := lc.Manager.GetMap(struct{}{}, &m); err == nil {
			for _, e := range m.Entries {
				if e.Server == id {
					return id, nil
				}
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	return id, errorf(CodeTimeout, "server %d registered but was not given a range", id)
}

// RemoveServer removes server id gracefully (Part E2).
func (lc *LocalCluster) RemoveServer(id uint32) error {
	return lc.Manager.RemoveServer(RemoveArgs{ID: id}, &Ack{})
}

// Close stops accepting connections on every node.
func (lc *LocalCluster) Close() {
	for _, l := range lc.listeners {
		l.Close()
	}
}
