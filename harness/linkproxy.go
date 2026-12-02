package harness

import (
	"math/rand/v2"
	"net"
	"sync"
	"sync/atomic"
	"time"
)

// linkProxy sits between one worker and the server and forwards bytes in both
// directions. It implements the scenario action delay_link: every chunk of
// data is held back by (ms ± jitter) before it is forwarded. Chunks are always
// forwarded in their original order, so TCP's byte-stream order is preserved;
// jitter changes how long each chunk waits, never the order.
//
// Message dropping (drop_link) is not emulated: dropping bytes inside a TCP
// stream would corrupt the RPC framing rather than lose one message.
type linkProxy struct {
	ln       net.Listener
	upstream string
	delayMs  atomic.Int64
	jitterMs atomic.Int64
	mu       sync.Mutex
	conns    []net.Conn
}

func newLinkProxy(upstream string) (*linkProxy, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	p := &linkProxy{ln: ln, upstream: upstream}
	go p.accept()
	return p, nil
}

func (p *linkProxy) Addr() string { return p.ln.Addr().String() }

// SetDelay changes the one-way delay applied to each direction from now on.
func (p *linkProxy) SetDelay(ms, jitterMs int64) {
	p.delayMs.Store(ms)
	p.jitterMs.Store(jitterMs)
}

func (p *linkProxy) delay() time.Duration {
	d, j := p.delayMs.Load(), p.jitterMs.Load()
	if j > 0 {
		d += rand.Int64N(2*j+1) - j
	}
	return time.Duration(max(d, 0)) * time.Millisecond
}

func (p *linkProxy) accept() {
	for {
		down, err := p.ln.Accept()
		if err != nil {
			return
		}
		up, err := net.Dial("tcp", p.upstream)
		if err != nil {
			down.Close()
			continue
		}
		p.mu.Lock()
		p.conns = append(p.conns, down, up)
		p.mu.Unlock()
		go p.pipe(up, down)
		go p.pipe(down, up)
	}
}

// pipe copies src to dst, delaying each chunk. A reader goroutine stamps every
// chunk with its due time; the writer forwards chunks in order once they are due.
func (p *linkProxy) pipe(dst, src net.Conn) {
	type chunk struct {
		data []byte
		due  time.Time
	}
	ch := make(chan chunk, 4096)
	go func() {
		defer close(ch)
		buf := make([]byte, 64<<10)
		for {
			n, err := src.Read(buf)
			if n > 0 {
				ch <- chunk{append([]byte(nil), buf[:n]...), time.Now().Add(p.delay())}
			}
			if err != nil {
				return
			}
		}
	}()
	for c := range ch {
		if wait := time.Until(c.due); wait > 0 {
			time.Sleep(wait)
		}
		if _, err := dst.Write(c.data); err != nil {
			// dst is gone: close both ends so the reader stops, and drain the
			// channel so the reader can never block on a full buffer.
			src.Close()
			dst.Close()
			for range ch {
			}
			return
		}
	}
	// src reached EOF: half-close dst so the other side sees EOF too.
	if tc, ok := dst.(*net.TCPConn); ok {
		_ = tc.CloseWrite()
	} else {
		_ = dst.Close()
	}
}

func (p *linkProxy) Close() {
	p.ln.Close()
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, c := range p.conns {
		c.Close()
	}
}
