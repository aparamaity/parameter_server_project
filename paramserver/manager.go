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
	changeMu sync.Mutex // serialises server joins and removals (Part E), one ownership change at a time
}

// WorkerArgs identifies a worker joining (with its first iteration) or leaving.
type WorkerArgs struct {
	Worker uint32
	Start  uint64
}

type serverInfo struct {
	ID      uint32
	Addr    string
	rpc     *rpc.Client
	Removed bool // left the cluster gracefully (Part E2); excluded from broadcasts
}

// RemoveArgs names a server to remove gracefully.
type RemoveArgs struct{ ID uint32 }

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
	if m.current.Version != 0 { // the cluster is running: this is a join (Part E1)
		reply.ID = uint32(len(m.servers))
		m.servers = append(m.servers, serverInfo{ID: reply.ID, Addr: args.Addr})
		go m.join(reply.ID)
		return nil
	}
	if len(m.servers) >= m.expected {
		return errorf(CodeUnavailable, "cluster still starting: retry the registration")
	}
	reply.ID = uint32(len(m.servers))
	m.servers = append(m.servers, serverInfo{ID: reply.ID, Addr: args.Addr})
	if len(m.servers) == m.expected {
		go m.assignInitial()
	}
	return nil
}

// activeIDs lists the servers that have not been removed. Call with m.mu held.
func (m *Manager) activeIDs() []uint32 {
	var ids []uint32
	for _, s := range m.servers {
		if !s.Removed {
			ids = append(ids, s.ID)
		}
	}
	return ids
}

// membersMsg is the current worker set. Call with m.mu held.
func (m *Manager) membersMsg() Members {
	msg := Members{Version: m.membersV, Start: make(map[uint32]uint64, len(m.workers))}
	for w, st := range m.workers {
		msg.Start[w] = st
	}
	return msg
}

// join adds a server that registered after start-up (Part E1):
//  1. give it an empty assignment (managed, owns nothing), and the worker set;
//  2. pick the range with the most model keys and split it at the midpoint;
//  3. have the newcomer Fetch the upper half from its owner (two-phase transfer);
//  4. publish map version+1, after telling both servers what they now own.
//
// The newcomer only owns the range once it holds the data, and the map is
// published only after that, so a client is never routed to an empty server.
func (m *Manager) join(id uint32) {
	<-m.ready
	m.changeMu.Lock()
	defer m.changeMu.Unlock()
	m.mu.Lock()
	cur, rule := m.current, m.rule
	m.mu.Unlock()
	if err := m.callServer(id, "ParameterServer.Assign", Assignment{Version: cur.Version, Width: m.width, Rule: rule}); err != nil {
		log.Printf("manager: join of server %d failed (assign): %v", id, err)
		return
	}
	m.memberMu.Lock()
	m.mu.Lock()
	msg := m.membersMsg()
	m.mu.Unlock()
	err := m.callServer(id, "ParameterServer.SetMembers", msg)
	m.memberMu.Unlock()
	if err != nil {
		log.Printf("manager: join of server %d failed (members): %v", id, err)
		return
	}
	i, size := largestEntry(cur.Entries, m.numKeys)
	if size < 2 {
		log.Printf("manager: server %d joined but no range is large enough to split", id)
		return
	}
	e := cur.Entries[i]
	mid := e.Range.Begin + size/2
	r := Range{mid, e.Range.End}
	var rep FetchReply
	if err := m.callServerReply(id, "ParameterServer.Fetch", FetchArgs{Range: r, From: e.Addr, NewVersion: cur.Version + 1, Inherit: true}, &rep); err != nil {
		log.Printf("manager: join of server %d failed (fetch [%d, %d) from server %d): %v", id, r.Begin, r.End, e.Server, err)
		return
	}
	if joinPublishDelay > 0 {
		time.Sleep(joinPublishDelay) // test hook: widen the window before the map is published
	}
	m.mu.Lock()
	addr := m.servers[id].Addr
	m.mu.Unlock()
	next := OwnershipMap{Version: cur.Version + 1, Width: cur.Width}
	next.Entries = append(next.Entries, cur.Entries[:i]...)
	next.Entries = append(next.Entries, MapEntry{Range: Range{e.Range.Begin, mid}, Server: e.Server, Addr: e.Addr},
		MapEntry{Range: r, Server: id, Addr: addr})
	next.Entries = append(next.Entries, cur.Entries[i+1:]...)
	m.publish(next, []uint32{e.Server, id})
	log.Printf("manager: server %d joined with [%d, %d) from server %d (%d keys copied, %d changed during the copy); map version %d",
		id, r.Begin, r.End, e.Server, rep.SnapshotKeys, rep.ChangedKeys, next.Version)
}

// joinPublishDelay is a test hook: a pause between a join's transfer and the
// publication of the new map (0 in production).
var joinPublishDelay time.Duration

// RemoveServer removes a server gracefully (RPC "Manager.RemoveServer", Part E2):
// each of its ranges is fetched by a neighbouring server (left if possible) with
// the two-phase transfer, then the map is published without it.
func (m *Manager) RemoveServer(args RemoveArgs, _ *Ack) error {
	<-m.ready
	m.changeMu.Lock()
	defer m.changeMu.Unlock()
	m.mu.Lock()
	if int(args.ID) >= len(m.servers) || m.servers[args.ID].Removed {
		m.mu.Unlock()
		return errorf(CodeInvalidArgument, "no active server %d", args.ID)
	}
	if len(m.activeIDs()) < 2 {
		m.mu.Unlock()
		return errorf(CodeInvalidArgument, "cannot remove the last server")
	}
	cur, from := m.current, m.servers[args.ID].Addr
	m.mu.Unlock()
	next := OwnershipMap{Version: cur.Version + 1, Width: cur.Width, Entries: append([]MapEntry(nil), cur.Entries...)}
	touched := []uint32{args.ID}
	var firstErr error
	for i, e := range next.Entries {
		if e.Server != args.ID {
			continue
		}
		nb := i - 1 // neighbours never share an owner (adjacent entries are merged)
		if nb < 0 {
			nb = i + 1
		}
		to := next.Entries[nb]
		var rep FetchReply
		if err := m.callServerReply(to.Server, "ParameterServer.Fetch", FetchArgs{Range: e.Range, From: from, NewVersion: next.Version}, &rep); err != nil {
			firstErr = fmt.Errorf("moving [%d, %d) to server %d: %w", e.Range.Begin, e.Range.End, to.Server, err)
			break // publish what has moved so far
		}
		next.Entries[i].Server, next.Entries[i].Addr = to.Server, to.Addr
		touched = append(touched, to.Server)
		log.Printf("manager: removing server %d: [%d, %d) moved to server %d (%d keys, %d changed during the copy)",
			args.ID, e.Range.Begin, e.Range.End, to.Server, rep.SnapshotKeys, rep.ChangedKeys)
	}
	next.Entries = mergeEntries(next.Entries)
	m.publish(next, touched)
	if firstErr != nil {
		return firstErr
	}
	m.mu.Lock()
	m.servers[args.ID].Removed = true
	m.mu.Unlock()
	log.Printf("manager: server %d removed; map version %d", args.ID, next.Version)
	return nil
}

// publish tells the touched servers what they own in next, then makes next the
// current map. Servers are told first, so clients never see a map ahead of them.
func (m *Manager) publish(next OwnershipMap, touched []uint32) {
	m.mu.Lock()
	rule := m.rule
	m.mu.Unlock()
	seen := map[uint32]bool{}
	for _, id := range touched {
		if seen[id] {
			continue
		}
		seen[id] = true
		var ranges []Range
		for _, e := range next.Entries {
			if e.Server == id {
				ranges = append(ranges, e.Range)
			}
		}
		if err := m.callServer(id, "ParameterServer.Assign", Assignment{Version: next.Version, Ranges: ranges, Width: m.width, Rule: rule}); err != nil {
			log.Printf("manager: assigning map version %d to server %d: %v", next.Version, id, err)
		}
	}
	m.mu.Lock()
	m.current = next
	m.mu.Unlock()
}

// largestEntry returns the entry holding the most model keys [0, numKeys).
func largestEntry(entries []MapEntry, numKeys uint64) (int, uint64) {
	best, bestSize := 0, uint64(0)
	for i, e := range entries {
		var size uint64
		if e.Range.Begin < numKeys {
			size = min(e.Range.End, numKeys) - e.Range.Begin
		}
		if size > bestSize {
			best, bestSize = i, size
		}
	}
	return best, bestSize
}

// mergeEntries joins adjacent entries with the same owner.
func mergeEntries(entries []MapEntry) []MapEntry {
	var out []MapEntry
	for _, e := range entries {
		if n := len(out); n > 0 && out[n-1].Server == e.Server && out[n-1].Range.End == e.Range.Begin {
			out[n-1].Range.End = e.Range.End
			continue
		}
		out = append(out, e)
	}
	return out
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
	ids := m.activeIDs()
	m.mu.Unlock()
	for _, id := range ids {
		if err := m.callServer(id, "ParameterServer.SetUpdater", rule); err != nil {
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
	ids := m.activeIDs()
	m.mu.Unlock()
	for _, id := range ids {
		var st ServerStats
		if err := m.callServerReply(id, "ParameterServer.Stats", struct{}{}, &st); err != nil {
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
	msg := m.membersMsg()
	ids := m.activeIDs()
	m.mu.Unlock()
	for _, id := range ids {
		if err := m.callServer(id, "ParameterServer.SetMembers", msg); err != nil {
			return fmt.Errorf("server %d: %w", id, err)
		}
	}
	return nil
}
