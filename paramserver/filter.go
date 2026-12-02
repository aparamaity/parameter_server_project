package paramserver

import "math"

// Threshold filter (Part D, brief "filters"): a key whose gradient entries all
// have magnitude below the threshold is not sent. A filtered entry means a zero
// gradient: for SGD, w - lr*0 = w, so dropping the key is exactly equivalent.
//
// Cost: updates smaller than the threshold are lost, not delayed, so the model
// only converges to roughly the threshold level. Error feedback (keeping the
// dropped residual on the worker and adding it to the next push) would fix that
// at the price of per-key worker state; it is not implemented.

// filterResult is one part's push after filtering.
type filterResult struct {
	target  Target
	values  []float64
	mask    []byte // sparse + key cache: bit i set = original key i kept
	dropped int    // keys not sent
}

// keepRows reports, for each key of a part, whether any of its gradient
// entries reaches the threshold.
func keepRows(values []float64, width int, threshold float64) []bool {
	keep := make([]bool, len(values)/width)
	for i := range keep {
		for _, g := range values[i*width : (i+1)*width] {
			if math.Abs(g) >= threshold {
				keep[i] = true
				break
			}
		}
	}
	return keep
}

// filterPart applies the threshold to one part. With threshold <= 0 nothing changes.
//   - sparse, no key cache: send only the kept keys and their values;
//   - sparse with key cache: keep the original key list (so its cached signature
//     still matches) and send a keep-mask plus the kept values;
//   - dense: send a sparse list of the kept keys if that is smaller, otherwise
//     the range with dropped entries set to 0.
func filterPart(t Target, values []float64, width int, threshold float64, keyCache bool) filterResult {
	n := len(values) / width
	if threshold <= 0 || n == 0 {
		return filterResult{target: t, values: values}
	}
	keep := keepRows(values, width, threshold)
	kept := 0
	for _, k := range keep {
		if k {
			kept++
		}
	}
	res := filterResult{dropped: n - kept}
	if kept == n {
		res.target, res.values = t, values
		return res
	}
	if t.Dense {
		// Sparse costs a key id per kept key; dense costs every value.
		if kept*(1+width) < n*width {
			res.target = Target{Keys: make([]uint64, 0, kept)}
			for i, k := range keep {
				if k {
					res.target.Keys = append(res.target.Keys, t.Begin+uint64(i))
					res.values = append(res.values, values[i*width:(i+1)*width]...)
				}
			}
			return res
		}
		res.target, res.values = t, make([]float64, len(values))
		for i, k := range keep {
			if k {
				copy(res.values[i*width:(i+1)*width], values[i*width:(i+1)*width])
			}
		}
		return res
	}
	if keyCache {
		res.target, res.mask = t, make([]byte, (n+7)/8)
		for i, k := range keep {
			if k {
				res.mask[i/8] |= 1 << (i % 8)
				res.values = append(res.values, values[i*width:(i+1)*width]...)
			}
		}
		return res
	}
	res.target = Target{Keys: make([]uint64, 0, kept)}
	for i, k := range keep {
		if k {
			res.target.Keys = append(res.target.Keys, t.Keys[i])
			res.values = append(res.values, values[i*width:(i+1)*width]...)
		}
	}
	return res
}

// applyMask selects the keys a keep-mask marks (server side).
func applyMask(keys []uint64, mask []byte) ([]uint64, error) {
	if len(mask) != (len(keys)+7)/8 {
		return nil, errorf(CodeInvalidArgument, "keep-mask of %d bytes for %d keys", len(mask), len(keys))
	}
	out := make([]uint64, 0, len(keys))
	for i, k := range keys {
		if mask[i/8]&(1<<(i%8)) != 0 {
			out = append(out, k)
		}
	}
	return out, nil
}
