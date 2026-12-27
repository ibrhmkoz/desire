package desire_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ibrhmkoz/desire"
)

func TestLeafAndZeroValue(t *testing.T) {
	var zero desire.Node
	if zero.Score() != 0 || zero.Name() != "" {
		t.Fatalf("zero Node must return empty values, got score=%v name=%q", zero.Score(), zero.Name())
	}
	if _, ok := zero.At("Speed"); ok {
		t.Fatal("zero.At(Speed) must return ok=false")
	}
	if got, ok := zero.At(""); !ok || got.Score() != 0 {
		t.Fatalf(`zero.At("") = (%v, %v), want (0, true)`, got.Score(), ok)
	}

	cases := []struct {
		raw  float64
		want float64
	}{
		{math.NaN(), 0},
		{math.Inf(-1), 0},
		{-0.25, 0},
		{math.Copysign(0, -1), 0},
		{0, 0},
		{0.625, 0.625},
		{1, 1},
		{1.4, 1},
		{math.Inf(1), 1},
	}
	for _, tc := range cases {
		leaf := desire.Leaf("Speed", tc.raw)
		if leaf.Name() != "Speed" || leaf.Score() != tc.want || math.Signbit(leaf.Score()) {
			t.Errorf("Leaf(%v): name=%q score=%v (signbit=%v), want %v", tc.raw, leaf.Name(), leaf.Score(), math.Signbit(leaf.Score()), tc.want)
		}
	}

	speed := desire.Leaf("Speed", 0.5)
	if got, ok := speed.At("Speed"); !ok || got.Score() != 0.5 {
		t.Fatalf("speed.At(Speed) = (%v, %v), want (0.5, true)", got.Score(), ok)
	}
	if got, ok := speed.At("Missing"); ok || got.Name() != "" || got.Score() != 0 {
		t.Fatalf("speed.At(Missing) = (%q, %v, %v), want empty false", got.Name(), got.Score(), ok)
	}

	unnamed := desire.Leaf("", 0.8)
	if got, ok := unnamed.At(""); !ok || got.Score() != 0.8 {
		t.Fatalf(`unnamed.At("") = (%v, %v), want (0.8, true)`, got.Score(), ok)
	}
}

func TestCombinators(t *testing.T) {
	high := desire.Leaf("High", 0.90)
	low := desire.Leaf("Low", 0.40)

	minNode := desire.Min("Min", high, low)
	harmNode := desire.Harmonic("Harmonic", high, low)
	geomNode := desire.Geometric("Geometric", high, low)

	if !(math.Abs(minNode.Score()-0.40) <= 1e-12) {
		t.Errorf("Min = %.6f, want 0.40", minNode.Score())
	}
	if !(math.Abs(harmNode.Score()-2*0.90*0.40/1.30) <= 1e-12) {
		t.Errorf("Harmonic = %.6f, want %.6f", harmNode.Score(), 2*0.90*0.40/1.30)
	}
	if !(math.Abs(geomNode.Score()-0.60) <= 1e-12) {
		t.Errorf("Geometric = %.6f, want 0.60", geomNode.Score())
	}

	// Zero is the continuous bottom of [0, 1] across every combinator.
	failed := desire.Leaf("Failed", 0.00)
	if desire.Min("D", high, failed).Score() != 0 {
		t.Error("Min must score 0 when a child is 0")
	}
	if desire.Harmonic("D", high, failed).Score() != 0 {
		t.Error("Harmonic must score 0 when a child is 0")
	}
	if desire.Geometric("D", high, failed).Score() != 0 {
		t.Error("Geometric must score 0 when a child is 0")
	}
	if desire.WeightedHarmonic("D", desire.Weight(high, 4), desire.Weight(failed, 1)).Score() != 0 {
		t.Error("WeightedHarmonic must score 0 when an active child is 0")
	}
	if desire.WeightedGeometric("D", desire.Weight(high, 4), desire.Weight(failed, 1)).Score() != 0 {
		t.Error("WeightedGeometric must score 0 when an active child is 0")
	}

	// Empty inputs create named branches that score 0.
	emptyMin := desire.Min("Empty")
	if emptyMin.Name() != "Empty" || emptyMin.Score() != 0 {
		t.Errorf("Min on empty children: name=%q score=%v", emptyMin.Name(), emptyMin.Score())
	}
	if desire.Harmonic("Empty").Score() != 0 {
		t.Error("Harmonic on empty children must score 0")
	}
	if desire.Geometric("Empty").Score() != 0 {
		t.Error("Geometric on empty children must score 0")
	}
	if desire.WeightedHarmonic("Empty").Score() != 0 {
		t.Error("WeightedHarmonic on empty children must score 0")
	}
	if desire.WeightedGeometric("Empty").Score() != 0 {
		t.Error("WeightedGeometric on empty children must score 0")
	}

	// Tiny positive scores must not overflow reciprocals in Harmonic.
	tinyA := desire.Leaf("TinyA", 1e-310)
	tinyB := desire.Leaf("TinyB", 1e-310)
	tinyC := desire.Leaf("TinyC", 2e-310)
	if got := desire.Harmonic("TinySame", tinyA, tinyB).Score(); got != 1e-310 {
		t.Errorf("Harmonic(1e-310, 1e-310) = %g, want 1e-310", got)
	}
	tinyMin := desire.Min("TinyMin", tinyA, tinyC).Score()
	tinyHarm := desire.Harmonic("TinyHarm", tinyA, tinyC).Score()
	tinyGeom := desire.Geometric("TinyGeom", tinyA, tinyC).Score()
	if !(tinyMin > 0 && tinyMin <= tinyHarm && tinyHarm <= tinyGeom) {
		t.Errorf("tiny ordering broken: min=%g harm=%g geom=%g", tinyMin, tinyHarm, tinyGeom)
	}
}

func TestWeightedCombinators(t *testing.T) {
	rigor := desire.Leaf("Rigor", 0.90)
	speed := desire.Leaf("Speed", 0.50)

	// Unnormalized 4:1 must match normalized 0.80:0.20.
	harmA := desire.WeightedHarmonic("D", desire.Weight(rigor, 4), desire.Weight(speed, 1)).Score()
	harmB := desire.WeightedHarmonic("D", desire.Weight(rigor, 0.80), desire.Weight(speed, 0.20)).Score()
	if !(math.Abs(harmA-harmB) <= 1e-12) {
		t.Errorf("WeightedHarmonic normalization mismatch: %.12f vs %.12f", harmA, harmB)
	}
	wantHarm := 1 / (0.80/0.90 + 0.20/0.50)
	if !(math.Abs(harmA-wantHarm) <= 1e-12) {
		t.Errorf("WeightedHarmonic = %.6f, want %.6f", harmA, wantHarm)
	}

	geomA := desire.WeightedGeometric("D", desire.Weight(rigor, 4), desire.Weight(speed, 1)).Score()
	geomB := desire.WeightedGeometric("D", desire.Weight(rigor, 0.80), desire.Weight(speed, 0.20)).Score()
	if !(math.Abs(geomA-geomB) <= 1e-12) {
		t.Errorf("WeightedGeometric normalization mismatch: %.12f vs %.12f", geomA, geomB)
	}
	wantGeom := math.Pow(0.90, 0.80) * math.Pow(0.50, 0.20)
	if !(math.Abs(geomA-wantGeom) <= 1e-12) {
		t.Errorf("WeightedGeometric = %.6f, want %.6f", geomA, wantGeom)
	}

	// Non-positive and non-finite weights drop out without skewing remaining active weights.
	dead := desire.Leaf("Dead", 0)
	for _, badWeight := range []float64{0, -2, math.NaN(), math.Inf(1), math.Inf(-1)} {
		hGot := desire.WeightedHarmonic("H", desire.Weight(rigor, 4), desire.Weight(speed, 1), desire.Weight(dead, badWeight)).Score()
		if !(math.Abs(hGot-wantHarm) <= 1e-12) {
			t.Errorf("WeightedHarmonic with bad weight %v = %.6f, want %.6f", badWeight, hGot, wantHarm)
		}
		gGot := desire.WeightedGeometric("G", desire.Weight(rigor, 4), desire.Weight(speed, 1), desire.Weight(dead, badWeight)).Score()
		if !(math.Abs(gGot-wantGeom) <= 1e-12) {
			t.Errorf("WeightedGeometric with bad weight %v = %.6f, want %.6f", badWeight, gGot, wantGeom)
		}
	}

	// An active zero child with an underflowing relative weight still zeroes the score without NaN.
	if got := desire.WeightedHarmonic("UnderflowH", desire.Weight(dead, 1e-200), desire.Weight(rigor, 1e200)).Score(); got != 0 {
		t.Errorf("WeightedHarmonic underflow zero = %v, want 0", got)
	}
	if got := desire.WeightedGeometric("UnderflowG", desire.Weight(dead, 1e-200), desire.Weight(rigor, 1e200)).Score(); got != 0 {
		t.Errorf("WeightedGeometric underflow zero = %v, want 0", got)
	}

	// Huge finite weights normalize without overflowing to +Inf.
	hugeA := desire.Leaf("A", 0.10)
	hugeB := desire.Leaf("B", 0.10)
	if got := desire.WeightedHarmonic("HugeH", desire.Weight(hugeA, 1e308), desire.Weight(hugeB, 1e308)).Score(); got != 0.10 {
		t.Errorf("WeightedHarmonic huge weights = %.16f, want 0.10", got)
	}
	if got := desire.WeightedGeometric("HugeG", desire.Weight(hugeA, 1e308), desire.Weight(hugeB, 1e308)).Score(); got != 0.10 {
		t.Errorf("WeightedGeometric huge weights = %.16f, want 0.10", got)
	}

	// All-1.0 children stay exact 1.0 across tricky denominators.
	allOneWeighted := desire.WeightedHarmonic(
		"Rollout",
		desire.Weight(desire.Leaf("API", 1), 2),
		desire.Weight(desire.Leaf("DB", 1), 3),
		desire.Weight(desire.Leaf("Cache", 1), 1),
	)
	if allOneWeighted.Score() != 1 {
		t.Errorf("WeightedHarmonic(1, 1, 1) with 2:3:1 = %.17f, want exact 1", allOneWeighted.Score())
	}

	nineOnes := make([]desire.Node, 9)
	for i := range nineOnes {
		nineOnes[i] = desire.Leaf("L", 1)
	}
	if got := desire.Harmonic("Nine", nineOnes...).Score(); got != 1 {
		t.Errorf("Harmonic on 9 ones = %.17f, want exact 1", got)
	}

	// All-inactive weights score 0 and drop every child from lookup.
	allDropped := desire.WeightedGeometric(
		"AllDropped",
		desire.Weight(desire.Leaf("A", 0.90), 0),
		desire.Weight(desire.Leaf("B", 0.80), math.NaN()),
		desire.Weight(desire.Leaf("C", 0.70), math.Inf(1)),
	)
	if allDropped.Name() != "AllDropped" || allDropped.Score() != 0 {
		t.Errorf("allDropped = (name=%q score=%v), want named zero-score branch", allDropped.Name(), allDropped.Score())
	}
	if _, ok := allDropped.At("A"); ok {
		t.Error("At(A) on allDropped branch must return ok=false")
	}
	if got := desire.WeightedHarmonic("ZeroWeight", desire.Weight(rigor, 0), desire.Weight(speed, -1)).Score(); got != 0 {
		t.Errorf("WeightedHarmonic on inactive weights = %v, want 0", got)
	}
}

func TestTreeLookup(t *testing.T) {
	detection := desire.Leaf("Detection", 0.90)
	fidelity := desire.Leaf("Fidelity", 0.80)
	diagnosis := desire.Harmonic("Diagnosis", detection, fidelity)

	primary := desire.Leaf("Primary", 0.95)
	replica := desire.Leaf("Replica", 0.70)
	availability := desire.Min("Availability", primary, replica)

	service := desire.WeightedGeometric(
		"Service",
		desire.Weight(diagnosis, 0.60),
		desire.Weight(availability, 0.40),
	)

	if got, ok := service.At("Service"); !ok || got.Name() != "Service" || got.Score() != service.Score() {
		t.Fatalf("At(Service) = (%v, %v), want root (%v, true)", got.Score(), ok, service.Score())
	}
	if got, ok := service.At("Diagnosis"); !ok || got.Name() != "Diagnosis" || got.Score() != diagnosis.Score() {
		t.Fatalf("At(Diagnosis) = (%v, %v), want (%v, true)", got.Score(), ok, diagnosis.Score())
	}
	if got, ok := service.At("Replica"); !ok || got.Name() != "Replica" || got.Score() != 0.70 {
		t.Fatalf("At(Replica) = (%v, %v), want (0.70, true)", got.Score(), ok)
	}
	if got, ok := service.At("Unknown"); ok || got.Name() != "" || got.Score() != 0 {
		t.Fatalf("At(Unknown) = (%q, %v, %v), want empty false", got.Name(), got.Score(), ok)
	}

	// Pre-order traversal visits root and left subtrees before right siblings, including through unnamed branches.
	duplicate := desire.Geometric(
		"Dup",
		desire.Min("", desire.Leaf("Target", 0.40)),
		desire.Leaf("Target", 0.90),
	)
	if got, ok := duplicate.At("Target"); !ok || got.Score() != 0.40 {
		t.Fatalf("At(Target) = (%v, %v), want first pre-order match (0.40, true)", got.Score(), ok)
	}
	if got, ok := duplicate.At(""); !ok || got.Score() != 0.40 {
		t.Fatalf(`duplicate.At("") = (%v, %v), want (0.40, true)`, got.Score(), ok)
	}

	// At distinguishes a found zero-scoring node (ok=true) from a missing name (ok=false).
	zeroNamed := desire.Min("Root", desire.Leaf("HTTP5xx", 0))
	if got, ok := zeroNamed.At("HTTP5xx"); !ok || got.Name() != "HTTP5xx" || got.Score() != 0 {
		t.Fatalf("At(HTTP5xx) = (%q, %v, %v), want (HTTP5xx, 0, true)", got.Name(), got.Score(), ok)
	}

	// At skips dropped branches and descendants of dropped subtrees.
	canaryGroup := desire.Harmonic("CanaryGroup", desire.Leaf("CanaryAPI", 0.90), desire.Leaf("CanaryDB", 0.00))
	withDropped := desire.WeightedGeometric(
		"Mixed",
		desire.Weight(desire.Leaf("Latency", 0.10), 0),
		desire.Weight(canaryGroup, 0),
		desire.Weight(desire.Node{}, 0),
		desire.Weight(desire.Leaf("Latency", 0.90), 1),
		desire.Weight(desire.Leaf("Disabled", 0.50), 0),
	)
	if got, ok := withDropped.At("Latency"); !ok || got.Score() != 0.90 {
		t.Fatalf("At(Latency) = (%v, %v), want (0.90, true)", got.Score(), ok)
	}
	for _, droppedName := range []string{"Disabled", "CanaryGroup", "CanaryAPI"} {
		if _, ok := withDropped.At(droppedName); ok {
			t.Fatalf("At(%q) must return ok=false for dropped branch", droppedName)
		}
	}
	if got, ok := canaryGroup.At("CanaryAPI"); !ok || got.Score() != 0.90 {
		t.Fatalf("canaryGroup.At(CanaryAPI) = (%v, %v), want (0.90, true)", got.Score(), ok)
	}

	// Active zero Node children pull score to 0 while named siblings remain queryable.
	withZero := desire.Min("Partial", desire.Node{}, desire.Leaf("Present", 0.80))
	if withZero.Score() != 0 {
		t.Fatalf("Min with zero Node child = %v, want 0", withZero.Score())
	}
	if got, ok := withZero.At("Present"); !ok || got.Score() != 0.80 {
		t.Fatalf("withZero.At(Present) = (%v, %v), want (0.80, true)", got.Score(), ok)
	}

	weightedZero := desire.WeightedGeometric(
		"WeightedZero",
		desire.Weight(desire.Node{}, 1),
		desire.Weight(desire.Leaf("Present", 0.80), 1),
	)
	if weightedZero.Score() != 0 {
		t.Fatalf("WeightedGeometric with active zero Node = %v, want 0", weightedZero.Score())
	}
	if got, ok := weightedZero.At("Present"); !ok || got.Score() != 0.80 {
		t.Fatalf("WeightedZero.At(Present) = (%v, %v), want (0.80, true)", got.Score(), ok)
	}

	// Mutating a caller slice after construction never mutates an evaluated tree.
	slice := []desire.Node{desire.Leaf("Original", 0.75)}
	builtMin := desire.Min("RootMin", slice...)
	builtGeom := desire.Geometric("RootGeom", slice...)
	slice[0] = desire.Leaf("Mutated", 0.10)
	if _, ok := builtMin.At("Original"); !ok {
		t.Fatal("Min lost Original child after caller slice mutation")
	}
	if _, ok := builtMin.At("Mutated"); ok {
		t.Fatal("Min retained caller slice alias")
	}
	if _, ok := builtGeom.At("Original"); !ok {
		t.Fatal("Geometric lost Original child after caller slice mutation")
	}
	if _, ok := builtGeom.At("Mutated"); ok {
		t.Fatal("Geometric retained caller slice alias")
	}
}

func TestAlgebraicProperties(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 19))

	for trial := range 300 {
		x := rng.Float64()
		y := rng.Float64()
		z := rng.Float64()
		w1 := 0.1 + rng.Float64()*5
		w2 := 0.1 + rng.Float64()*5
		w3 := 0.1 + rng.Float64()*5

		a := desire.Leaf("A", x)
		b := desire.Leaf("B", y)
		c := desire.Leaf("C", z)

		// Equal weights preserve Min <= Harmonic <= Geometric.
		minScore := desire.Min("N", a, b, c).Score()
		harmScore := desire.Harmonic("N", a, b, c).Score()
		geomScore := desire.Geometric("N", a, b, c).Score()
		for i, got := range []float64{minScore, harmScore, geomScore} {
			if math.IsNaN(got) || got < 0 || got > 1 {
				t.Fatalf("trial %d op %d out of [0, 1]: %v", trial, i, got)
			}
		}
		if minScore > harmScore || harmScore > geomScore+1e-12 {
			t.Fatalf("trial %d ordering broken: min=%.15f harm=%.15f geom=%.15f", trial, minScore, harmScore, geomScore)
		}

		// Weighted ordering preserves Min <= WeightedHarmonic <= WeightedGeometric.
		wa := desire.Weight(a, w1)
		wb := desire.Weight(b, w2)
		wc := desire.Weight(c, w3)
		wHarm := desire.WeightedHarmonic("N", wa, wb, wc).Score()
		wGeom := desire.WeightedGeometric("N", wa, wb, wc).Score()
		if minScore > wHarm || wHarm > wGeom+1e-12 {
			t.Fatalf("trial %d weighted ordering broken: min=%.15f harm=%.15f geom=%.15f", trial, minScore, wHarm, wGeom)
		}

		// Permutation invariance: reordering children preserves the score.
		if !(math.Abs(desire.Harmonic("N", c, a, b).Score()-harmScore) <= 1e-12) {
			t.Fatalf("trial %d Harmonic permutation drift", trial)
		}
		if !(math.Abs(desire.Geometric("N", c, a, b).Score()-geomScore) <= 1e-12) {
			t.Fatalf("trial %d Geometric permutation drift", trial)
		}
		if !(math.Abs(desire.WeightedHarmonic("N", wc, wa, wb).Score()-wHarm) <= 1e-12) {
			t.Fatalf("trial %d WeightedHarmonic permutation drift", trial)
		}
		if !(math.Abs(desire.WeightedGeometric("N", wc, wa, wb).Score()-wGeom) <= 1e-12) {
			t.Fatalf("trial %d WeightedGeometric permutation drift", trial)
		}

		// Monotonicity: raising one child never lowers the parent score.
		aUp := desire.Leaf("A", min(1, x+0.05))
		waUp := desire.Weight(aUp, w1)
		if desire.Min("N", aUp, b, c).Score() < minScore {
			t.Fatalf("trial %d Min violated monotonicity", trial)
		}
		if desire.Harmonic("N", aUp, b, c).Score() < harmScore-1e-12 {
			t.Fatalf("trial %d Harmonic violated monotonicity", trial)
		}
		if desire.Geometric("N", aUp, b, c).Score() < geomScore-1e-12 {
			t.Fatalf("trial %d Geometric violated monotonicity", trial)
		}
		if desire.WeightedHarmonic("N", waUp, wb, wc).Score() < wHarm-1e-12 {
			t.Fatalf("trial %d WeightedHarmonic violated monotonicity", trial)
		}
		if desire.WeightedGeometric("N", waUp, wb, wc).Score() < wGeom-1e-12 {
			t.Fatalf("trial %d WeightedGeometric violated monotonicity", trial)
		}

		// Exact idempotency: every combinator preserves f(x, x, x) == x without drift.
		u1 := desire.Leaf("S1", x)
		u2 := desire.Leaf("S2", x)
		u3 := desire.Leaf("S3", x)
		same1 := desire.Weight(u1, w1)
		same2 := desire.Weight(u2, w2)
		same3 := desire.Weight(u3, w3)
		for i, got := range []float64{
			desire.Min("N", u1, u2, u3).Score(),
			desire.Harmonic("N", u1, u2, u3).Score(),
			desire.Geometric("N", u1, u2, u3).Score(),
			desire.WeightedHarmonic("N", same1, same2, same3).Score(),
			desire.WeightedGeometric("N", same1, same2, same3).Score(),
		} {
			if got != x {
				t.Fatalf("trial %d idempotency broken at %d: got %.17f, want %.17f", trial, i, got, x)
			}
		}
	}
}
