package paramserver

import "math"

// UpdateRule names a server-side update rule and its parameters. Rules are
// chosen by name rather than sent as code: the server only runs rules it
// knows, so a client cannot make it execute arbitrary code.
//
//	"sgd"    w <- w - lr*g                (the default)
//	"sgd_l2" w <- w - lr*(g + lambda*w)   (SGD with an L2 regulariser)
//
// Both rules are linear in g, so applying two pushes one after the other
// equals applying their sum once: per-push application *is* aggregation.
type UpdateRule struct {
	Name         string
	LearningRate float64
	Lambda       float64 // sgd_l2 only; note it is applied once per push
}

// SGD returns the default rule with the given learning rate.
func SGD(lr float64) UpdateRule { return UpdateRule{Name: "sgd", LearningRate: lr} }

// compile validates the rule and returns the per-value update function.
func (r UpdateRule) compile() (func(w, g float64) float64, error) {
	if math.IsNaN(r.LearningRate) || math.IsInf(r.LearningRate, 0) || r.LearningRate <= 0 {
		return nil, errorf(CodeInvalidArgument, "learning rate must be a finite number > 0, got %v", r.LearningRate)
	}
	lr, lam := r.LearningRate, r.Lambda
	switch r.Name {
	case "sgd", "":
		return func(w, g float64) float64 { return w - lr*g }, nil
	case "sgd_l2":
		if math.IsNaN(lam) || math.IsInf(lam, 0) || lam < 0 {
			return nil, errorf(CodeInvalidArgument, "lambda must be a finite number >= 0, got %v", lam)
		}
		return func(w, g float64) float64 { return w - lr*(g+lam*w) }, nil
	default:
		return nil, errorf(CodeInvalidArgument, "unknown update rule %q (known: sgd, sgd_l2)", r.Name)
	}
}
