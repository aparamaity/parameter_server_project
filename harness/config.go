// Package harness emulates training workers that drive the parameter server
// through its client API (coursework Part B, brief section 5).
package harness

import (
	"encoding/json"
	"fmt"
	"os"

	"dscoursework/paramserver"
)

// Config mirrors the experiment file of brief section 5.3, written as JSON
// (the standard library has no YAML parser). Same file + same seed must
// reproduce the same key sets, compute times and gradients.
type Config struct {
	Experiment    string              `json:"experiment"`
	Seed          uint64              `json:"seed"`
	Cluster       ClusterConfig       `json:"cluster"`
	Consistency   ConsistencyConfig   `json:"consistency"`
	Model         ModelConfig         `json:"model"`
	Workers       WorkersConfig       `json:"workers"`
	Access        AccessConfig        `json:"access"`
	Gradient      GradientConfig      `json:"gradient"`
	Scenario      []EventConfig       `json:"scenario"`
	Output        OutputConfig        `json:"output"`
	Optimizations OptimizationsConfig `json:"optimizations"`
}

// OptimizationsConfig selects Part D communication optimisations; all are off
// by default, which is the baseline.
type OptimizationsConfig struct {
	KeyCache        bool    `json:"key_cache"`        // send key-list signatures instead of repeated key lists
	Precision       string  `json:"precision"`        // value encoding: "f64" (default), "f64packed", "f32"
	FilterThreshold float64 `json:"filter_threshold"` // skip keys whose |gradient| entries are all below this; 0 = off
}

type ClusterConfig struct {
	Servers     int `json:"servers"`
	Replication int `json:"replication"` // accepted for compatibility; replication is Part F (not implemented)
}

type ConsistencyConfig struct {
	Mode string `json:"mode"` // sequential | bounded | eventual
	Tau  int    `json:"tau"`  // used when mode == bounded; sequential means tau = 0, eventual means tau = infinity
}

type ModelConfig struct {
	NumKeys      uint64  `json:"num_keys"`
	ValueWidth   int     `json:"value_width"`
	Init         string  `json:"init"` // only "zeros" is supported (the server initialises absent keys to zero)
	LearningRate float64 `json:"learning_rate"`
	Target       Dist    `json:"target"` // hidden w*
}

type WorkersConfig struct {
	Count      int        `json:"count"`
	Iterations int        `json:"iterations"`
	ComputeMs  Dist       `json:"compute_ms"`
	Stragglers Stragglers `json:"stragglers"`
}

type Stragglers struct {
	Fraction float64 `json:"fraction"`
	Slowdown float64 `json:"slowdown"`
}

type AccessConfig struct {
	Mode        string  `json:"mode"` // sparse | dense
	KeysPerIter int     `json:"keys_per_iter"`
	ZipfS       float64 `json:"zipf_s"`
	Scatter     bool    `json:"scatter"`
	RangeSize   uint64  `json:"range_size"` // dense mode
}

type GradientConfig struct {
	Type     string  `json:"type"` // target_diff | fixed
	NoiseStd float64 `json:"noise_std"`
}

// Dist describes a random distribution: normal(mean, std), lognormal(median, sigma) or const(mean).
type Dist struct {
	Dist   string  `json:"dist"`
	Mean   float64 `json:"mean"`
	Std    float64 `json:"std"`
	Median float64 `json:"median"`
	Sigma  float64 `json:"sigma"`
}

// EventConfig is one scenario event (brief section 5.6). Exactly one trigger is set.
type EventConfig struct {
	At     Trigger         `json:"at"`
	Action string          `json:"action"`
	Target int             `json:"target,omitempty"`
	Args   json.RawMessage `json:"args,omitempty"`
}

type Trigger struct {
	TimeS     *float64 `json:"time_s,omitempty"`
	Iteration *int     `json:"iteration,omitempty"`
}

type OutputConfig struct {
	Dir             string `json:"dir"`
	ObserverEveryMs int    `json:"observer_every_ms"`
}

// LoadConfig reads and validates a JSON experiment file.
func LoadConfig(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := c.Validate(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &c, nil
}

// Validate rejects configurations the harness cannot run, with a message naming the field.
func (c *Config) Validate() error {
	m, w, a := c.Model, c.Workers, c.Access
	switch {
	case c.Cluster.Servers < 1:
		return fmt.Errorf("cluster.servers must be >= 1")
	case m.NumKeys < uint64(c.Cluster.Servers):
		return fmt.Errorf("model.num_keys must be at least cluster.servers")
	case m.NumKeys == 0:
		return fmt.Errorf("model.num_keys must be > 0")
	case m.ValueWidth < 1:
		return fmt.Errorf("model.value_width must be >= 1")
	case m.Init != "" && m.Init != "zeros":
		return fmt.Errorf("model.init %q unsupported (only zeros)", m.Init)
	case !(m.LearningRate > 0):
		return fmt.Errorf("model.learning_rate must be > 0")
	case w.Count < 1 || w.Iterations < 1:
		return fmt.Errorf("workers.count and workers.iterations must be >= 1")
	case w.Stragglers.Fraction < 0 || w.Stragglers.Fraction > 1:
		return fmt.Errorf("workers.stragglers.fraction must be in [0, 1]")
	case w.Stragglers.Fraction > 0 && w.Stragglers.Slowdown < 1:
		return fmt.Errorf("workers.stragglers.slowdown must be >= 1")
	}
	switch a.Mode {
	case "sparse":
		if a.KeysPerIter < 1 {
			return fmt.Errorf("access.keys_per_iter must be >= 1")
		}
		if !(a.ZipfS > 1) {
			return fmt.Errorf("access.zipf_s must be > 1 (Go's Zipf sampler requires s > 1)")
		}
	case "dense":
		if a.RangeSize < 1 || a.RangeSize > m.NumKeys {
			return fmt.Errorf("access.range_size must be in [1, num_keys]")
		}
	default:
		return fmt.Errorf("access.mode %q must be sparse or dense", a.Mode)
	}
	switch c.Gradient.Type {
	case "target_diff", "fixed":
	default:
		return fmt.Errorf("gradient.type %q must be target_diff or fixed", c.Gradient.Type)
	}
	switch c.Consistency.Mode {
	case "sequential", "eventual":
	case "bounded":
		if c.Consistency.Tau < 1 {
			return fmt.Errorf("consistency.tau must be >= 1 for bounded mode (tau = 0 is sequential)")
		}
	default:
		return fmt.Errorf("consistency.mode %q must be sequential, bounded or eventual", c.Consistency.Mode)
	}
	if c.Optimizations.FilterThreshold < 0 {
		return fmt.Errorf("optimizations.filter_threshold must be >= 0")
	}
	if _, err := paramserver.ParsePrecision(c.Optimizations.Precision); err != nil {
		return fmt.Errorf("optimizations.precision: %w", err)
	}
	for i, e := range c.Scenario {
		if (e.At.TimeS == nil) == (e.At.Iteration == nil) {
			return fmt.Errorf("scenario[%d]: set exactly one of at.time_s or at.iteration", i)
		}
	}
	return nil
}

// Option converts the config to the client library's consistency option.
func (c ConsistencyConfig) Option() paramserver.Consistency {
	switch c.Mode {
	case "sequential":
		return paramserver.Consistency{Mode: paramserver.Sequential}
	case "bounded":
		return paramserver.Consistency{Mode: paramserver.Bounded, Tau: uint32(c.Tau)}
	default:
		return paramserver.Consistency{Mode: paramserver.Eventual}
	}
}

// TauValue returns the delay bound: 0 for sequential, -1 meaning "infinite" for eventual.
func (c ConsistencyConfig) TauValue() int {
	switch c.Mode {
	case "sequential":
		return 0
	case "eventual":
		return -1
	default:
		return c.Tau
	}
}
