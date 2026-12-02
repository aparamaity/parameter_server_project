package paramserver

import (
	"encoding/binary"
	"hash/fnv"
)

// Key caching (Part D): when a worker and a server exchange the same key list
// again (a pull of K followed by a push to K), the second message carries a
// short signature instead of the list.
//
// The server cannot verify a signature against keys it was not sent, so a
// hash collision would silently use the wrong key list. With 64-bit FNV-1a and
// n distinct lists cached per worker, the probability is about n^2 / 2^64,
// negligible for our runs; the key count is also checked.

// keyCacheSize bounds the lists remembered per worker on each server.
const keyCacheSize = 64

// keySig is the signature of a sparse key list: FNV-1a over the count and keys.
func keySig(keys []uint64) uint64 {
	h := fnv.New64a()
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], uint64(len(keys)))
	h.Write(b[:])
	for _, k := range keys {
		binary.LittleEndian.PutUint64(b[:], k)
		h.Write(b[:])
	}
	if s := h.Sum64(); s != 0 {
		return s
	}
	return 1 // 0 means "no signature" on the wire
}

// keyCache is one worker's cache on one server: signature -> key list, with
// first-in-first-out eviction.
type keyCache struct {
	lists map[uint64][]uint64
	order []uint64
}

func (c *keyCache) put(sig uint64, keys []uint64) {
	if c.lists == nil {
		c.lists = map[uint64][]uint64{}
	}
	if _, ok := c.lists[sig]; ok {
		return
	}
	if len(c.order) >= keyCacheSize {
		delete(c.lists, c.order[0])
		c.order = c.order[1:]
	}
	c.lists[sig] = append([]uint64(nil), keys...)
	c.order = append(c.order, sig)
}

func (c *keyCache) get(sig uint64, count uint32) ([]uint64, bool) {
	if c == nil { // this worker has cached nothing on this server yet
		return nil, false
	}
	keys, ok := c.lists[sig]
	if !ok || uint32(len(keys)) != count {
		return nil, false
	}
	return keys, true
}
