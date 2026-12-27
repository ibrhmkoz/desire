package desire

import (
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"text/tabwriter"
)

const (
	minScore  = 1e-9
	minWeight = 1e-6
	maxWeight = 1e15
)

// Weighted pairs a child node with its relative weight at a weighted combinator.
// The zero value has weight 0 and drops out of the tree.
type Weighted struct {
	node   Node
	weight float64
}

// Weight pairs a node with a relative weight in [0, 1e15] for weighted mean combinators.
// Weights below 1e-6 (including 0) drop the branch out of the tree.
// Weight panics if weight is NaN, negative, or above 1e15.
func Weight(node Node, weight float64) Weighted {
	if !(0 <= weight && weight <= maxWeight) {
		panic(fmt.Sprintf("desire: weight %v out of [0, 1e15]", weight))
	}
	if weight < minWeight {
		weight = 0
	}
	return Weighted{node: node, weight: weight}
}

// Node is an evaluated [0, 1] desirability node in a score tree. The zero value scores 0.
type Node struct {
	name     string
	operator string
	score    float64
	children []edge
}

type edge struct {
	node  Node
	label string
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
		if found, ok := child.node.At(name); ok {
			return found, true
		}
	}
	return Node{}, false
}

// String formats the evaluated subtree in pre-order with aligned [0, 1] scores.
func (n Node) String() string {
	if n.name == "" && n.operator == "" {
		return fmt.Sprintf("%.4f", n.score)
	}
	var out strings.Builder
	tw := tabwriter.NewWriter(&out, 0, 0, 2, ' ', 0)
	fmt.Fprintf(tw, "%s\t%.4f", n.heading(""), n.score)
	n.writeChildren(tw, "")
	tw.Flush()
	return out.String()
}

func (n Node) writeChildren(w io.Writer, indent string) {
	for i, child := range n.children {
		branch, next := "├─ ", indent+"│  "
		if i == len(n.children)-1 { //alel:ignore equivalent: loop index i is bounded by len(n.children)-1
			branch, next = "└─ ", indent+"   "
		}
		fmt.Fprintf(w, "\n%s\t%.4f", indent+branch+child.node.heading(child.label), child.node.score)
		child.node.writeChildren(w, next)
	}
}

func (n Node) heading(weight string) string {
	var parts []string
	if weight != "" {
		parts = append(parts, weight)
	}
	if n.name != "" {
		parts = append(parts, n.name)
	}
	if n.operator != "" {
		parts = append(parts, "("+n.operator+")")
	}
	return strings.Join(parts, " ")
}

// Leaf constructs an atomic [0, 1] node.
// Scores below 1e-9 settle to 0. Leaf panics if score is NaN or outside [0, 1].
func Leaf(name string, score float64) Node {
	if !(0 <= score && score <= 1) {
		panic(fmt.Sprintf("desire: leaf %q score %v out of [0, 1]", name, score))
	}
	if score < minScore {
		score = 0
	}
	return Node{name: name, score: score}
}

// Min selects the weakest child with zero compensation.
func Min(name string, children ...Node) Node {
	if len(children) == 0 {
		return newBranch(name, "min", 0, nil)
	}
	lowest := children[0].score
	for _, child := range children[1:] {
		lowest = min(lowest, child.score)
	}
	return newBranch(name, "min", lowest, unweightedEdges(children))
}

// Harmonic computes the equal-weight harmonic mean for bottleneck pairs.
func Harmonic(name string, children ...Node) Node {
	return combineEqual(name, "harmonic", children, harmonicMean)
}

// WeightedHarmonic computes the weighted harmonic mean with active weights normalized to 1.
// Zero and sub-1e-6 weights drop out.
func WeightedHarmonic(name string, children ...Weighted) Node {
	return combineWeighted(name, "harmonic", children, harmonicMean)
}

// Geometric computes the equal-weight geometric mean for proportional trade-offs.
func Geometric(name string, children ...Node) Node {
	return combineEqual(name, "geometric", children, geometricMean)
}

// WeightedGeometric computes the weighted geometric mean with active weights normalized to 1.
// Zero and sub-1e-6 weights drop out.
func WeightedGeometric(name string, children ...Weighted) Node {
	return combineWeighted(name, "geometric", children, geometricMean)
}

type term struct {
	score  float64
	weight float64
}

func combineEqual(name, operator string, children []Node, mean func([]term) float64) Node {
	if len(children) == 0 {
		return newBranch(name, operator, 0, nil)
	}
	weight := 1.0 / float64(len(children))
	terms := make([]term, len(children))
	for i, child := range children {
		terms[i] = term{score: child.score, weight: weight}
	}
	return newBranch(name, operator, mean(terms), unweightedEdges(children))
}

func combineWeighted(name, operator string, children []Weighted, mean func([]term) float64) Node {
	terms, active := normalizeWeights(children)
	if len(terms) == 0 {
		return newBranch(name, operator, 0, nil)
	}
	return newBranch(name, operator, mean(terms), active)
}

func normalizeWeights(children []Weighted) ([]term, []edge) {
	var total float64
	for _, child := range children {
		total += child.weight
	}
	var terms []term
	var active []edge
	for _, child := range children {
		if child.weight == 0 { //alel:ignore equivalent: Weight enforces child.weight >= 0
			continue
		}
		terms = append(terms, term{score: child.node.score, weight: child.weight / total})
		active = append(active, edge{node: child.node})
	}
	sole := len(active) == 1 //alel:ignore equivalent: loop below does not run when len(active) == 0
	for i := range active {
		active[i].label = formatPercent(terms[i].weight, sole)
	}
	return terms, active
}

func formatPercent(weight float64, sole bool) string {
	if sole {
		return "100%"
	}
	percent := int(math.Round(weight * 100))
	if percent == 0 { //alel:ignore equivalent: positive weight makes rounded percent >= 0
		return "<1%"
	}
	if percent == 100 { //alel:ignore equivalent: normalized weight <= 1 caps rounded percent at 100
		return "99%"
	}
	return strconv.Itoa(percent) + "%"
}

func scoreBounds(terms []term) (low, high float64) {
	low, high = terms[0].score, terms[0].score
	for _, t := range terms[1:] {
		low = min(low, t.score)
		high = max(high, t.score)
	}
	return low, high
}

func harmonicMean(terms []term) float64 {
	low, high := scoreBounds(terms)
	var sum float64
	for _, t := range terms {
		sum += t.weight / t.score
	}
	return min(high, max(low, 1/sum))
}

func geometricMean(terms []term) float64 {
	low, high := scoreBounds(terms)
	product := 1.0
	for _, t := range terms {
		product *= math.Pow(t.score, t.weight)
	}
	return min(high, max(low, product))
}

func unweightedEdges(children []Node) []edge {
	edges := make([]edge, len(children))
	for i, child := range children {
		edges[i] = edge{node: child}
	}
	return edges
}

func newBranch(name, operator string, score float64, children []edge) Node {
	return Node{name: name, operator: operator, score: score, children: children}
}
