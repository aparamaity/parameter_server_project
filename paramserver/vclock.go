package paramserver

import (
	"slices"
	"sort"
)

// ClockEntry is one component of a vector clock.
type ClockEntry struct {
	Worker uint32
	Iter   uint64
}

// VClock is a vector clock (brief 2.6, Lecture 5): for each worker, the latest
// iteration of that worker reflected in some data. It is stored as entries
// sorted by worker; a missing worker means 0. VClocks are never modified in
// place (copy-on-write), so segments created by a split can share one safely.
type VClock []ClockEntry

// Get returns the component for worker w.
func (c VClock) Get(w uint32) uint64 {
	i := sort.Search(len(c), func(i int) bool { return c[i].Worker >= w })
	if i < len(c) && c[i].Worker == w {
		return c[i].Iter
	}
	return 0
}

// with returns a copy of c in which worker w's component is max(old, iter).
func (c VClock) with(w uint32, iter uint64) VClock {
	i := sort.Search(len(c), func(i int) bool { return c[i].Worker >= w })
	if i < len(c) && c[i].Worker == w {
		if c[i].Iter >= iter {
			return c
		}
		out := slices.Clone(c)
		out[i].Iter = iter
		return out
	}
	out := make(VClock, 0, len(c)+1)
	out = append(out, c[:i]...)
	out = append(out, ClockEntry{w, iter})
	return append(out, c[i:]...)
}

// Equal reports whether two clocks have the same components (missing = 0).
func (c VClock) Equal(d VClock) bool { return c.LessOrEqual(d) && d.LessOrEqual(c) }

// LessOrEqual is the vector-clock order: c <= d iff c[k] <= d[k] for every worker k.
func (c VClock) LessOrEqual(d VClock) bool {
	for _, e := range c {
		if e.Iter > d.Get(e.Worker) {
			return false
		}
	}
	return true
}

// Concurrent: neither clock is <= the other (Lecture 5).
func (c VClock) Concurrent(d VClock) bool { return !c.LessOrEqual(d) && !d.LessOrEqual(c) }

// Max is the component-wise maximum.
func (c VClock) Max(d VClock) VClock {
	out := c
	for _, e := range d {
		out = out.with(e.Worker, e.Iter)
	}
	return out
}

// clockBlock is the number of keys per storage block of rangeClocks.
const clockBlock = 1024

// rangeClocks keeps one vector clock per key range (brief C3, Figure 4).
//
// Logically the key space is a sequence of segments, each with one clock; a
// push splits segments only at its own boundaries and raises the pushing
// worker's component inside them; neighbouring segments with equal clocks are
// merged again. Physically the segments are stored in blocks of clockBlock
// keys, and only blocks that were ever updated exist (an absent block has the
// zero clock). Blocks keep updates local: a push touches only the blocks it
// covers instead of shifting one huge sorted list. Count() reports the
// *logical* number of clocks, joining equal segments across block edges, so
// blocking never inflates the measured count.
type rangeClocks struct {
	blocks map[uint64]*clockBlockSegs // block index -> segments
}

type clockSeg struct {
	begin uint64 // the segment ends where the next one begins (or at the block end)
	c     VClock
}

type clockBlockSegs struct{ segs []clockSeg }

func newRangeClocks() *rangeClocks { return &rangeClocks{blocks: map[uint64]*clockBlockSegs{}} }

func blockBounds(b uint64) (uint64, uint64) {
	start := b * clockBlock
	end := start + clockBlock
	if end < start { // overflow at the very top of the key space
		end = ^uint64(0)
	}
	return start, end
}

// update records that worker pushed iteration iter to every key in r.
func (rc *rangeClocks) update(r Range, worker uint32, iter uint64) {
	rc.apply(r, func(c VClock) VClock { return c.with(worker, iter) })
}

// set overwrites the clock of every key in r (used when a range is installed
// on its new owner, Part E). r must be bounded: it visits every block of r.
func (rc *rangeClocks) set(r Range, c VClock) {
	rc.apply(r, func(VClock) VClock { return c })
}

func (rc *rangeClocks) apply(r Range, f func(VClock) VClock) {
	if r.Begin >= r.End {
		return
	}
	for b := r.Begin / clockBlock; ; b++ {
		bs, be := blockBounds(b)
		lo, hi := max(r.Begin, bs), min(r.End, be)
		if lo < hi {
			rc.applyBlock(b, bs, be, lo, hi, f)
		}
		if be >= r.End || be == ^uint64(0) {
			return
		}
	}
}

// ClockSegment is one range with one clock, as exported for a range transfer.
type ClockSegment struct {
	Range Range
	Clock VClock
}

// segmentsIn returns the non-zero clock segments overlapping r, clipped to r.
// Only stored blocks are visited, so r may be huge (the last server's range).
func (rc *rangeClocks) segmentsIn(r Range) []ClockSegment {
	var out []ClockSegment
	for _, b := range rc.blocksIn(r) {
		_, be := blockBounds(b)
		segs := rc.blocks[b].segs
		for i, sg := range segs {
			end := be
			if i+1 < len(segs) {
				end = segs[i+1].begin
			}
			lo, hi := max(sg.begin, r.Begin), min(end, r.End)
			if lo >= hi || len(sg.c) == 0 {
				continue
			}
			if n := len(out); n > 0 && out[n-1].Range.End == lo && out[n-1].Clock.Equal(sg.c) {
				out[n-1].Range.End = hi // join equal neighbours across a storage-block edge
				continue
			}
			out = append(out, ClockSegment{Range{lo, hi}, sg.c})
		}
	}
	return out
}

// clear forgets the clocks of r (the old owner after a transfer).
func (rc *rangeClocks) clear(r Range) {
	for _, b := range rc.blocksIn(r) {
		bs, be := blockBounds(b)
		if r.Begin <= bs && be <= r.End {
			delete(rc.blocks, b) // the whole block lies inside r
		} else {
			rc.applyBlock(b, bs, be, max(r.Begin, bs), min(r.End, be), func(VClock) VClock { return nil })
		}
	}
}

// blocksIn lists the stored blocks overlapping r, in key order.
func (rc *rangeClocks) blocksIn(r Range) []uint64 {
	var idx []uint64
	for b := range rc.blocks {
		bs, be := blockBounds(b)
		if bs < r.End && be > r.Begin {
			idx = append(idx, b)
		}
	}
	slices.Sort(idx)
	return idx
}

func (rc *rangeClocks) applyBlock(b, bs, be, lo, hi uint64, f func(VClock) VClock) {
	blk := rc.blocks[b]
	if blk == nil {
		blk = &clockBlockSegs{segs: []clockSeg{{begin: bs}}}
		rc.blocks[b] = blk
	}
	blk.splitAt(lo)
	if hi < be {
		blk.splitAt(hi)
	}
	for i := range blk.segs {
		if s := &blk.segs[i]; s.begin >= lo && s.begin < hi {
			s.c = f(s.c)
		}
	}
	blk.mergeEqual()
}

// splitAt makes sure a segment begins exactly at k (k inside the block).
func (blk *clockBlockSegs) splitAt(k uint64) {
	i := sort.Search(len(blk.segs), func(i int) bool { return blk.segs[i].begin > k }) - 1
	if blk.segs[i].begin == k {
		return
	}
	blk.segs = slices.Insert(blk.segs, i+1, clockSeg{begin: k, c: blk.segs[i].c})
}

func (blk *clockBlockSegs) mergeEqual() {
	out := blk.segs[:1]
	for _, s := range blk.segs[1:] {
		if s.c.Equal(out[len(out)-1].c) {
			continue
		}
		out = append(out, s)
	}
	blk.segs = out
}

// updateKeys records a sparse push: consecutive keys form one run.
func (rc *rangeClocks) updateKeys(keys []uint64, worker uint32, iter uint64) {
	sorted := slices.Clone(keys)
	slices.Sort(sorted)
	for i := 0; i < len(sorted); {
		j := i + 1
		for j < len(sorted) && sorted[j] == sorted[j-1]+1 {
			j++
		}
		rc.update(Range{sorted[i], sorted[j-1] + 1}, worker, iter)
		i = j
	}
}

// at returns the clock of key k.
func (rc *rangeClocks) at(k uint64) VClock {
	blk := rc.blocks[k/clockBlock]
	if blk == nil {
		return nil
	}
	i := sort.Search(len(blk.segs), func(i int) bool { return blk.segs[i].begin > k }) - 1
	return blk.segs[i].c
}

// maxOver is the component-wise maximum clock over a target: for each worker,
// the latest of its iterations reflected anywhere in the target ("freshest data").
func (rc *rangeClocks) maxOver(t Target, keys []uint64) VClock {
	var out VClock
	if !t.Dense {
		for _, k := range keys {
			out = out.Max(rc.at(k))
		}
		return out
	}
	if t.Begin >= t.End {
		return nil
	}
	for b := t.Begin / clockBlock; ; b++ {
		_, be := blockBounds(b)
		if blk := rc.blocks[b]; blk != nil {
			for i, s := range blk.segs {
				end := be
				if i+1 < len(blk.segs) {
					end = blk.segs[i+1].begin
				}
				if s.begin < t.End && end > t.Begin {
					out = out.Max(s.c)
				}
			}
		}
		if be >= t.End || be == ^uint64(0) {
			return out
		}
	}
}

// count returns the number of logical clocks covering the given ranges (equal
// neighbours joined, untouched keys counted as zero-clock segments) and the
// number of physical segments stored.
func (rc *rangeClocks) count(owned []Range) (logical, physical int) {
	idx := make([]uint64, 0, len(rc.blocks))
	for b, blk := range rc.blocks {
		idx = append(idx, b)
		physical += len(blk.segs)
	}
	slices.Sort(idx)
	for _, r := range owned {
		if r.Begin >= r.End {
			continue
		}
		n := 0
		var prev VClock
		started := false
		visit := func(c VClock) {
			if !started || !c.Equal(prev) {
				n++
				prev, started = c, true
			}
		}
		cursor := r.Begin
		start := sort.Search(len(idx), func(i int) bool { _, be := blockBounds(idx[i]); return be > r.Begin })
		for _, b := range idx[start:] {
			bs, be := blockBounds(b)
			if bs >= r.End {
				break
			}
			if max(bs, r.Begin) > cursor {
				visit(nil) // untouched keys between blocks: zero clock
			}
			segs := rc.blocks[b].segs
			for i, s := range segs {
				end := be
				if i+1 < len(segs) {
					end = segs[i+1].begin
				}
				if end > r.Begin && s.begin < r.End {
					visit(s.c)
				}
			}
			cursor = min(be, r.End)
		}
		if cursor < r.End {
			visit(nil)
		}
		logical += n
	}
	return logical, physical
}
