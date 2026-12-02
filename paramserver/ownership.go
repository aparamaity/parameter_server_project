package paramserver

import (
	"math"
	"sort"
)

// Range is the half-open key interval [Begin, End).
type Range struct{ Begin, End uint64 }

func (r Range) contains(k uint64) bool { return r.Begin <= k && k < r.End }

// MapEntry says which server owns one range.
type MapEntry struct {
	Range  Range
	Server uint32
	Addr   string
}

// OwnershipMap is the manager's authoritative table (brief Part C2).
//
// Invariant: Entries are sorted by Range.Begin, contiguous and non-empty, and
// together cover [0, MaxUint64): every key except 2^64-1 has exactly one owner.
// Version increases whenever ownership changes, so a client can tell an old
// copy from a new one.
type OwnershipMap struct {
	Version uint64
	Width   int // value width of every key, so clients can split values
	Entries []MapEntry
}

// owner returns the index of the entry that owns key k.
func (m *OwnershipMap) owner(k uint64) int {
	return sort.Search(len(m.Entries), func(i int) bool { return m.Entries[i].Range.End > k })
}

// part is one server's share of a request.
type part struct {
	addr   string
	target Target
	values []float64 // push only: this part's values, key-major
	pos    []int     // sparse: position of each of this part's keys in the original request
	off    int       // dense: offset of this part's first key from the original Begin
	n      int       // number of keys in this part
	seq    uint64    // task id sequence number for this sub-request (push only)
}

// split divides a target (and, for a push, its values) by owner. Dense ranges
// become one contiguous sub-range per overlapping owner; sparse keys are grouped
// by owner, keeping their order. Each part remembers where its keys came from,
// so replies can be merged back into the caller's order.
func (m *OwnershipMap) split(t Target, values []float64, width int) []*part {
	var parts []*part
	if t.Dense {
		for i := m.owner(t.Begin); i < len(m.Entries) && m.Entries[i].Range.Begin < t.End; i++ {
			e := m.Entries[i]
			b, end := max(t.Begin, e.Range.Begin), min(t.End, e.Range.End)
			if b >= end {
				continue
			}
			p := &part{addr: e.Addr, target: Target{Dense: true, Begin: b, End: end}, off: int(b - t.Begin), n: int(end - b)}
			if values != nil {
				p.values = values[p.off*width : (p.off+p.n)*width]
			}
			parts = append(parts, p)
		}
		return parts
	}
	byOwner := map[int]*part{}
	var order []int
	for i, k := range t.Keys {
		o := m.owner(k)
		p := byOwner[o]
		if p == nil {
			p = &part{addr: m.Entries[o].Addr}
			byOwner[o] = p
			order = append(order, o)
		}
		p.target.Keys = append(p.target.Keys, k)
		p.pos = append(p.pos, i)
		if values != nil {
			p.values = append(p.values, values[i*width:(i+1)*width]...)
		}
		p.n++
	}
	for _, o := range order {
		parts = append(parts, byOwner[o])
	}
	return parts
}

// resplit splits a part that was rejected (stale map) using a newer map. The
// sub-parts' positions are translated back to the original request.
func (m *OwnershipMap) resplit(p *part, width int) []*part {
	subs := m.split(p.target, p.values, width)
	for _, s := range subs {
		if p.target.Dense {
			s.off += p.off
		} else {
			for i, q := range s.pos {
				s.pos[i] = p.pos[q]
			}
		}
	}
	return subs
}

// mergeInto copies a part's pulled values into the caller-ordered output.
func (p *part) mergeInto(out []float64, data []float64, width int) {
	if p.target.Dense {
		copy(out[p.off*width:(p.off+p.n)*width], data)
		return
	}
	for i, q := range p.pos {
		copy(out[q*width:(q+1)*width], data[i*width:(i+1)*width])
	}
}

// evenRanges splits [0, numKeys) into n equal contiguous ranges; the last one
// extends to MaxUint64 so that every key has an owner.
func evenRanges(numKeys uint64, n int) []Range {
	size := numKeys / uint64(n)
	rs := make([]Range, n)
	for i := range rs {
		rs[i] = Range{uint64(i) * size, uint64(i+1) * size}
	}
	rs[n-1].End = math.MaxUint64
	return rs
}
