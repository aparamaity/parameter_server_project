package paramserver

import (
	"fmt"
	"log"
	"net/rpc"
	"sync"
	"time"
)

// Manager owns the authoritative ownership map (brief Part C2). It is a
// control-plane component: clients fetch the map from it and then talk to
// servers directly, so the manager is never on the data path (like the GFS
// coordinator, Lecture 10).
//
// Start-up: the manager waits until `expected` servers have registered, splits
// [0, numKeys) into equal contiguous ranges (the last one extends to
// MaxUint64), tells every server its ranges, and only then publishes map
// version 1. A client can therefore never be routed to a server that does not
// yet know it owns the range.
type Manager struct {
	mu       sync.Mutex
	expected int
	numKeys  uint64
	width    int
	rule     UpdateRule
	servers  []serverInfo
	current  OwnershipMap // Version 0 = not ready yet
	ready    chan struct{}
	workers  map[uint32]uint64 // active workers -> first iteration (Part C4 membership)
	membersV uint64
	memberMu sync.Mutex // serialises membership broadcasts, so servers see versions in order
}

// WorkerArgs identifies a worker joining (with its first iteration) or leaving.
type WorkerArgs struct {
	Worker uint32
	Start  uint64
}

type serverInfo struct {
	ID   uint32
	Addr string
	rpc  *rpc.Client
}

// RegisterArgs / RegisterReply: a server announcing itself to the manager.
type RegisterArgs struct{ Addr string }
type RegisterReply struct{ ID uint32 }

func NewManager(expected int, numKeys uint64, width int, rule UpdateRule) (*Manager, error) {
	if expected < 1 {
		return nil, errorf(CodeInvalidArgument, "need at least one server, got %d", expected)
	}
	if numKeys < uint64(expected) {
		return nil, errorf(CodeInvalidArgument, "num_keys %d is smaller than the number of servers %d", numKeys, expected)
	}
	if width < 1 {
		return nil, errorf(CodeInvalidArgument, "width must be >= 1, got %d", width)
	}
	if _, err := rule.compile(); err != nil {
		return nil, err
	}
	return &Manager{expected: expected, numKeys: numKeys, width: width, rule: rule, ready: make(chan struct{}),
		workers: map[uint32]uint64{}}, nil
}

// Register is called by each server at start-up (RPC "Manager.Register").
func (m *Manager) Register(args RegisterArgs, reply *RegisterReply) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, s := range m.servers {
		if s.Addr == args.Addr {
			reply.ID = s.ID // idempotent: a server retrying its registration keeps its id
			return nil
		}
	}
	if len(m.servers) >= m.expected {
		return errorf(CodeUnavailable, "cluster already has %d servers (adding servers is Part E)", m.expected)
	}
	reply.ID = uint32(len(m.servers))
	m.servers = append(m.servers, serverInfo{ID: reply.ID, Addr: args.Addr})
	if len(m.servers) == m.expected {
		go m.assignInitial()
	}
	return nil
}

func (m *Manager) assignInitial() {
	m.mu.Lock()
	servers := append([]serverInfo(nil), m.servers...)
	ranges := evenRanges(m.numKeys, len(servers))
	next := OwnershipMap{Version: 1, Width: m.width}
	for i, r := range ranges {
		next.Entries = append(next.Entries, MapEntry{Range: r, Server: servers[i].ID, Addr: servers[i].Addr})
	}
	rule := m.rule
	m.mu.Unlock()

	// Tell every server its ranges BEFORE publishing the map.
	for i := range servers {
		a := Assignment{Version: next.Version, Ranges: []Range{ranges[i]}, Width: m.width, Rule: rule}
		for attempt := 0; ; attempt++ {
			err := m.callServer(servers[i].ID, "ParameterServer.Assign", a)
			if err == nil {
				break
			}
			if attempt == 50 {
				log.Printf("manager: giving up assigning server %d (%s): %v", servers[i].ID, servers[i].Addr, err)
				return
			}
			time.Sleep(100 * time.Millisecond)
		}
	}
	m.mu.Lock()
	m.current = next
	m.mu.Unlock()
	close(m.ready)
	log.Printf("manager: published ownership map version %d with %d servers", next.Version, len(servers))
}

// callServer makes an RPC to a server, (re)connecting if needed.
func (m *Manager) callServer(id uint32, method string, args any) error {
	var ack Ack
	return m.callServerReply(id, method, args, &ack)
}

func (m *Manager) callServerReply(id uint32, method string, args, reply any) error {
	m.mu.Lock()
	s := &m.servers[id]
	c, addr := s.rpc, s.Addr
	m.mu.Unlock()
	if c == nil {
		var err error
		if c, err = rpc.Dial("tcp", addr); err != nil {
			return classify(err)
		}
		m.mu.Lock()
		m.servers[id].rpc = c
		m.mu.Unlock()
	}
	if err := c.Call(method, args, reply); err != nil {
		if CodeOf(classify(err)) == CodeUnavailable {
			m.mu.Lock()
			m.servers[id].rpc = nil // reconnect next time
			m.mu.Unlock()
		}
		return classify(err)
	}
	return nil
}

// GetMap returns the current ownership map (RPC "Manager.GetMap").
func (m *Manager) GetMap(_ struct{}, reply *OwnershipMap) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.current.Version == 0 {
		return errorf(CodeUnavailable, "cluster not ready: %d of %d servers registered", len(m.servers), m.expected)
	}
	reply.Version, reply.Width = m.current.Version, m.current.Width
	reply.Entries = append([]MapEntry(nil), m.current.Entries...)
	return nil
}

// SetUpdater changes the update rule on every server (RPC "Manager.SetUpdater").
func (m *Manager) SetUpdater(rule UpdateRule, _ *Ack) error {
	if _, err := rule.compile(); err != nil {
		return err
	}
	<-m.ready
	m.mu.Lock()
	m.rule = rule
	n := len(m.servers)
	m.mu.Unlock()
	for id := 0; id < n; id++ {
		if err := m.callServer(uint32(id), "ParameterServer.SetUpdater", rule); err != nil {
			return fmt.Errorf("server %d: %w", id, err)
		}
	}
	return nil
}

// ClusterStats collects every server's statistics (RPC "Manager.Stats").
type ClusterStats struct {
	Servers []ServerStats
	Clocks  int // total logical clocks across servers
}

func (m *Manager) Stats(_ struct{}, reply *ClusterStats) error {
	<-m.ready
	m.mu.Lock()
	n := len(m.servers)
	m.mu.Unlock()
	for id := 0; id < n; id++ {
		var st ServerStats
		if err := m.callServerReply(uint32(id), "ParameterServer.Stats", struct{}{}, &st); err != nil {
			return fmt.Errorf("server %d: %w", id, err)
		}
		reply.Servers = append(reply.Servers, st)
		reply.Clocks += st.Clocks
	}
	return nil
}

// RegisterWorker adds a worker to the active set and tells every server before
// replying, so the worker's first push is never awaited by nobody
// (RPC "Manager.RegisterWorker").
func (m *Manager) RegisterWorker(args WorkerArgs, _ *Ack) error {
	if args.Start == 0 {
		args.Start = 1
	}
	return m.changeMembers(func(w map[uint32]uint64) { w[args.Worker] = args.Start })
}

// DeregisterWorker removes a worker (left, or declared failed), so barriers and
// bounded pulls stop waiting for it (RPC "Manager.DeregisterWorker").
func (m *Manager) DeregisterWorker(args WorkerArgs, _ *Ack) error {
	return m.changeMembers(func(w map[uint32]uint64) { delete(w, args.Worker) })
}

func (m *Manager) changeMembers(change func(map[uint32]uint64)) error {
	<-m.ready
	m.memberMu.Lock()
	defer m.memberMu.Unlock()
	m.mu.Lock()
	change(m.workers)
	m.membersV++
	msg := Members{Version: m.membersV, Start: make(map[uint32]uint64, len(m.workers))}
	for w, st := range m.workers {
		msg.Start[w] = st
	}
	n := len(m.servers)
	m.mu.Unlock()
	for id := 0; id < n; id++ {
		if err := m.callServer(uint32(id), "ParameterServer.SetMembers", msg); err != nil {
			return fmt.Errorf("server %d: %w", id, err)
		}
	}
	return nil
}
