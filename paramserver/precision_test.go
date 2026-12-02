package paramserver

import (
	"math"
	"math/rand/v2"
	"reflect"
	"testing"
)

func TestPackRoundTrip(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	v := []float64{0, -0.5, 1e-30, 3.141592653589793, -1e30, math.SmallestNonzeroFloat64}
	for i := 0; i < 1000; i++ {
		v = append(v, r.NormFloat64()*math.Pow(10, float64(r.IntN(20)-10)))
	}
	exact, err := unpackValues(packValues(v, PrecisionF64Packed), PrecisionF64Packed)
	if err != nil || !reflect.DeepEqual(exact, v) {
		t.Fatalf("f64packed is not bit-exact (err %v)", err)
	}
	f32, err := unpackValues(packValues(v, PrecisionF32), PrecisionF32)
	if err != nil || len(f32) != len(v) {
		t.Fatal(err)
	}
	for i := range v {
		if math.Abs(v[i]) < 1e-37 || math.Abs(v[i]) > 1e37 {
			continue // outside float32's normal range: underflow / overflow are expected
		}
		if rel := math.Abs(f32[i]-v[i]) / math.Abs(v[i]); rel > math.Pow(2, -24) {
			t.Fatalf("value %g: float32 relative error %g > 2^-24", v[i], rel)
		}
	}
	if len(packValues(v, PrecisionF32)) != 4*len(v) || len(packValues(v, PrecisionF64Packed)) != 8*len(v) {
		t.Fatal("packed sizes must be 4 and 8 bytes per value")
	}
	if _, err := unpackValues(make([]byte, 6), PrecisionF32); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("6 bytes of f32: got %v, want INVALID_ARGUMENT", err)
	}
	if _, err := ParsePrecision("f16"); CodeOf(err) != CodeInvalidArgument {
		t.Fatal("unknown precision must be rejected")
	}
}

// f64packed must not change the model; f32 changes it only by rounding and
// sends fewer bytes than f64packed. Whether either beats the gob baseline
// depends on the data: gob writes each float64 as a variable-length number, so
// 0.0 costs 1 byte, while packing always costs 8 (or 4). This workload pulls
// mostly untouched keys (exactly 0), so f64packed is *larger* than the
// baseline here; X4 measures realistic workloads.
func TestPrecisionThroughCluster(t *testing.T) {
	base, baseBytes, _ := runSparse(t, ConnectOptions{}, 30)
	packed, packedBytes, _ := runSparse(t, ConnectOptions{Precision: PrecisionF64Packed}, 30)
	f32, f32Bytes, _ := runSparse(t, ConnectOptions{Precision: PrecisionF32}, 30)
	if !reflect.DeepEqual(base, packed) {
		t.Fatal("f64packed changed the final model")
	}
	maxRel, differs := 0.0, false
	for i := range base {
		if base[i] != f32[i] {
			differs = true
		}
		if base[i] != 0 {
			maxRel = max(maxRel, math.Abs(f32[i]-base[i])/math.Abs(base[i]))
		}
	}
	if !differs || maxRel > 1e-5 {
		t.Fatalf("f32: differs=%v, max relative error %g (want rounding-level differences)", differs, maxRel)
	}
	if f32Bytes >= packedBytes {
		t.Fatalf("bytes: f32 %d is not smaller than f64packed %d", f32Bytes, packedBytes)
	}
	t.Logf("bytes: baseline %d, f64packed %d (saving %.1f%%), f32 %d (saving %.1f%%), f32 max rel error %.2g",
		baseBytes, packedBytes, 100*(1-float64(packedBytes)/float64(baseBytes)),
		f32Bytes, 100*(1-float64(f32Bytes)/float64(baseBytes)), maxRel)
}

// Packed values are validated exactly like plain ones.
func TestPackedValuesValidated(t *testing.T) {
	lc := cluster(t, 1, 100, 1)
	direct, err := DialWorker(lc.ServerAddrs[0], 5)
	if err != nil {
		t.Fatal(err)
	}
	defer direct.Close()
	var a Ack
	bad := PushRequest{Target: Target{Keys: []uint64{1}}, Precision: PrecisionF32, Packed: []byte{1, 2, 3}}
	if err := direct.rpc.Call("ParameterServer.Push", bad, &a); CodeOf(classify(err)) != CodeInvalidArgument {
		t.Fatalf("3 packed bytes: got %v", err)
	}
	var v Values // a packed pull reply carries 4 bytes per value and no plain Data
	if err := direct.rpc.Call("ParameterServer.Pull", PullRequest{Target: Target{Keys: []uint64{1, 2, 3}}, Precision: PrecisionF32}, &v); err != nil {
		t.Fatal(err)
	}
	if v.Precision != PrecisionF32 || len(v.Packed) != 12 || v.Data != nil {
		t.Fatalf("f32 pull reply: precision %v, %d packed bytes, data %v", v.Precision, len(v.Packed), v.Data)
	}
	c, err := Connect(lc.ManagerAddr, 6, ConnectOptions{Precision: PrecisionF32})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	// 1e300 does not fit in float32: it becomes +Inf, which the server rejects.
	if _, err := c.Push(Target{Keys: []uint64{2}}, []float64{1e300}).Wait(testContext(t)); CodeOf(err) != CodeInvalidArgument {
		t.Fatalf("overflowing f32 value: got %v, want INVALID_ARGUMENT", err)
	}
}
