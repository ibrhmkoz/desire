package desire

import (
	"math"
	"slices"
)

// Weighted pairs a child node with its relative weight at a weighted combinator.
type Weighted struct {
	Node   Node
	Weight float64
}

// Weight pairs a node with a relative weight for weighted mean combinators.
func Weight(node Node, weight float64) Weighted {
	return Weighted{Node: node, Weight: weight}
}

// Node is an evaluated [0, 1] desirability node in a score tree. The zero value scores 0.
type Node struct {
	name     string
	score    float64
	children []Node
}

// Name returns the node's name, or "" if unnamed.
func (n Node) Name() string {
	return n.name
}

// Score returns the node's evaluated [0, 1] score.
func (n Node) Score() float64 {
	return n.score
}

// At finds the first active node with the given name in pre-order traversal (root first).
// Dropped branches are skipped.
func (n Node) At(name string) (Node, bool) {
	if n.name == name {
		return n, true
	}
	for _, child := range n.children {
		if found, ok := child.At(name); ok {
			return found, true
		}
	}
	return Node{}, false
}

// Leaf constructs an atomic [0, 1] node, clamping out-of-range scores and mapping NaN to 0.
func Leaf(name string, score float64) Node {
	return Node{name: name, score: clamp01(score)}
}

// Min selects the weakest child with zero compensation.
func Min(name string, children ...Node) Node {
	if len(children) == 0 {
		return branch(name, 0, nil)
	}
	lowest := children[0].Score()
	for _, child := range children[1:] {
		lowest = min(lowest, child.Score())
	}
	return branch(name, lowest, slices.Clone(children))
}

// Harmonic computes the equal-weight harmonic mean for bottleneck pairs.
func Harmonic(name string, children ...Node) Node {
	return combineEqual(name, children, harmonicTerms)
}

// WeightedHarmonic computes the weighted harmonic mean with positive weights normalized to 1.
// Non-positive or non-finite weights drop out.
func WeightedHarmonic(name string, children ...Weighted) Node {
	return combineWeighted(name, children, harmonicTerms)
}

// Geometric computes the equal-weight geometric mean for proportional trade-offs.
func Geometric(name string, children ...Node) Node {
	return combineEqual(name, children, geometricTerms)
}

// WeightedGeometric computes the weighted geometric mean with positive weights normalized to 1.
// Non-positive or non-finite weights drop out.
func WeightedGeometric(name string, children ...Weighted) Node {
	return combineWeighted(name, children, geometricTerms)
}

type term struct {
	score  float64
	weight float64
}

func combineEqual(name string, children []Node, reduce func([]term) float64) Node {
	if len(children) == 0 {
		return branch(name, 0, nil)
	}
	weight := 1.0 / float64(len(children))
	terms := make([]term, len(children))
	for i, child := range children {
		terms[i] = term{score: child.Score(), weight: weight}
	}
	return branch(name, reduce(terms), slices.Clone(children))
}

func combineWeighted(name string, children []Weighted, reduce func([]term) float64) Node {
	terms, active := normalizeWeights(children)
	if len(terms) == 0 {
		return branch(name, 0, nil)
	}
	return branch(name, reduce(terms), active)
}

func normalizeWeights(children []Weighted) ([]term, []Node) {
	var maxWeight float64
	for _, child := range children {
		if isActiveWeight(child.Weight) {
			maxWeight = max(maxWeight, child.Weight)
		}
	}

	// Scale by maxWeight before summing so large weights like 1e308 do not overflow to +Inf.
	var scaledTotal float64
	for _, child := range children {
		if isActiveWeight(child.Weight) {
			scaledTotal += child.Weight / maxWeight
		}
	}

	var terms []term
	var active []Node
	for _, child := range children {
		if !isActiveWeight(child.Weight) {
			continue
		}
		weight := (child.Weight / maxWeight) / scaledTotal
		if weight == 0 {
			continue
		}
		terms = append(terms, term{score: child.Node.Score(), weight: weight})
		active = append(active, child.Node)
	}
	return terms, active
}

func isActiveWeight(weight float64) bool {
	return weight > 0 && !math.IsInf(weight, 1)
}

func scoreBounds(terms []term) (lo, hi float64) {
	lo, hi = terms[0].score, terms[0].score
	for _, t := range terms[1:] {
		lo = min(lo, t.score)
		hi = max(hi, t.score)
	}
	return lo, hi
}

func harmonicTerms(terms []term) float64 {
	lo, hi := scoreBounds(terms)
	if lo == 0 {
		return 0
	}
	// Scale reciprocals by lo so tiny positive scores like 1e-310 never overflow to +Inf.
	var reciprocal float64
	for _, t := range terms {
		reciprocal += t.weight * (lo / t.score)
	}
	return min(hi, max(lo, lo/reciprocal))
}

func geometricTerms(terms []term) float64 {
	lo, hi := scoreBounds(terms)
	var logSum float64
	for _, t := range terms {
		logSum += t.weight * math.Log(t.score)
	}
	return min(hi, max(lo, math.Exp(logSum)))
}

func branch(name string, score float64, children []Node) Node {
	return Node{name: name, score: score, children: children}
}

func clamp01(score float64) float64 {
	if math.IsNaN(score) {
		return 0
	}
	return min(1, max(0, score))
}
