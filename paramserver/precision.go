package paramserver

import (
	"encoding/binary"
	"math"
)

// Precision selects how values travel on the wire (Part D). Servers always
// store and update in float64; only the transfer changes.
//
//	PrecisionF64       gob []float64: the baseline. gob writes each float64 as
//	                   its bytes reversed, as a variable-length integer: up to
//	                   9 bytes for a "random" value, fewer for round ones.
//	PrecisionF64Packed raw little-endian float64s in one []byte: 8 bytes per
//	                   value, bit-exact. Isolates the cost of gob's encoding.
//	PrecisionF32       raw little-endian float32s: 4 bytes per value; each
//	                   value is rounded to float32 (relative error <= 2^-24).
//	                   This is the brief's "reduced precision" filter.
type Precision uint8

const (
	PrecisionF64 Precision = iota
	PrecisionF64Packed
	PrecisionF32
)

func (p Precision) String() string {
	switch p {
	case PrecisionF64Packed:
		return "f64packed"
	case PrecisionF32:
		return "f32"
	default:
		return "f64"
	}
}

// ParsePrecision maps a config name ("", "f64", "f64packed", "f32") to a Precision.
func ParsePrecision(s string) (Precision, error) {
	switch s {
	case "", "f64":
		return PrecisionF64, nil
	case "f64packed":
		return PrecisionF64Packed, nil
	case "f32":
		return PrecisionF32, nil
	}
	return 0, errorf(CodeInvalidArgument, "unknown precision %q (f64, f64packed, f32)", s)
}

// packValues encodes values for the wire. It returns nil for PrecisionF64,
// which keeps using the plain []float64 field.
func packValues(v []float64, p Precision) []byte {
	switch p {
	case PrecisionF64Packed:
		b := make([]byte, 8*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint64(b[8*i:], math.Float64bits(x))
		}
		return b
	case PrecisionF32:
		b := make([]byte, 4*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(float32(x)))
		}
		return b
	}
	return nil
}

// unpackValues decodes packed values back to float64.
func unpackValues(b []byte, p Precision) ([]float64, error) {
	size := 8
	if p == PrecisionF32 {
		size = 4
	} else if p != PrecisionF64Packed {
		return nil, errorf(CodeInvalidArgument, "packed values with precision %s", p)
	}
	if len(b)%size != 0 {
		return nil, errorf(CodeInvalidArgument, "%d packed bytes is not a multiple of %d (%s)", len(b), size, p)
	}
	v := make([]float64, len(b)/size)
	for i := range v {
		if size == 8 {
			v[i] = math.Float64frombits(binary.LittleEndian.Uint64(b[8*i:]))
		} else {
			v[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
		}
	}
	return v, nil
}
