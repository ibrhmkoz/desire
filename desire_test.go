package desire_test

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/ibrhmkoz/desire"
	"github.com/ibrhmkoz/desire/internal/assert"
)

type rolloutMetrics struct {
	answered      float64
	correct       float64
	totalQueries  float64
	http5xx       float64
	totalRequests float64
	p99LatencyMs  float64
	replicaLagMs  float64
}

func evaluateRollout(m rolloutMetrics) desire.Node {
	quality := desire.Harmonic("Quality",
		ratioLeaf("Precision", m.correct, m.answered),
		ratioLeaf("Recall", m.correct, m.totalQueries),
	)
	reliability := desire.Min("Reliability",
		httpErrorsLeaf(m.http5xx, m.totalRequests),
		replicaLagLeaf(m.replicaLagMs),
	)
	latency := p99LatencyLeaf(m.p99LatencyMs)

	return desire.WeightedGeometric("Rollout",
		desire.Weight(quality, 4),
		desire.Weight(reliability, 4),
		desire.Weight(latency, 2),
	)
}

func ratioLeaf(name string, good, total float64) desire.Node {
	if !(total > 0 && good > 0) {
		return desire.Leaf(name, 0)
	}
	return desire.Leaf(name, min(1, good/total))
}

func httpErrorsLeaf(http5xx, totalRequests float64) desire.Node {
	if !(totalRequests > 0 && http5xx >= 0) {
		return desire.Leaf("HTTP5xx", 0)
	}
	rate := http5xx / totalRequests
	if rate >= 0.05 {
		return desire.Leaf("HTTP5xx", 0)
	}
	return desire.Leaf("HTTP5xx", 1-rate/0.05)
}

func replicaLagLeaf(lagMs float64) desire.Node {
	if !(0 <= lagMs && lagMs < 100) {
		return desire.Leaf("ReplicaLag", 0)
	}
	return desire.Leaf("ReplicaLag", 1-lagMs/100)
}

func p99LatencyLeaf(ms float64) desire.Node {
	if !(0 <= ms && ms < 500) {
		return desire.Leaf("P99Latency", 0)
	}
	if ms <= 50 {
		return desire.Leaf("P99Latency", 1)
	}
	return desire.Leaf("P99Latency", (500-ms)/450)
}

func TestHealthyRollout(t *testing.T) {
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 1000,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})

	assert.Prints(t, rollout, `
		Rollout (geometric)        0.8622
		├─ 40% Quality (harmonic)  0.9167
		│  ├─ Precision            0.9565
		│  └─ Recall               0.8800
		├─ 40% Reliability (min)   0.9000
		│  ├─ HTTP5xx              0.9000
		│  └─ ReplicaLag           0.9000
		└─ 20% P99Latency          0.7000
	`)

	for i, line := range strings.Split(rollout.String(), "\n") {
		if strings.HasSuffix(line, " ") {
			t.Fatalf("line %d has trailing spaces: %q", i, line)
		}
	}

	quality, ok := rollout.At("Quality")
	if !ok {
		t.Fatal("At(Quality) not found")
	}
	assert.Prints(t, quality, `
		Quality (harmonic)  0.9167
		├─ Precision        0.9565
		└─ Recall           0.8800
	`)

	latency, ok := rollout.At("P99Latency")
	if !ok {
		t.Fatal("At(P99Latency) not found")
	}
	assert.Prints(t, latency, `
		P99Latency  0.7000
	`)
}

func TestUnknownSignalIsNotFound(t *testing.T) {
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 1000,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})

	if missing, ok := rollout.At("UnknownSignal"); ok || missing.Name() != "" || missing.Score() != 0 {
		t.Fatalf("At(UnknownSignal) = (%q, %v, ok=%v), want empty false", missing.Name(), missing.Score(), ok)
	}
}

func TestRisingErrorsLowerRolloutSmoothlyToZero(t *testing.T) {
	metrics := rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       50,
		totalRequests: 10_000,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	}
	atHalfPercent := evaluateRollout(metrics).Score()

	metrics.http5xx = 250
	atTwoAndHalfPercent := evaluateRollout(metrics).Score()
	if !(atTwoAndHalfPercent < atHalfPercent) {
		t.Errorf("score at 2.5%% errors (%v) must drop below 0.5%% errors (%v)", atTwoAndHalfPercent, atHalfPercent)
	}

	metrics.http5xx = 450
	atFourAndHalfPercent := evaluateRollout(metrics).Score()
	if !(atFourAndHalfPercent < atTwoAndHalfPercent) {
		t.Errorf("score at 4.5%% errors (%v) must drop below 2.5%% errors (%v)", atFourAndHalfPercent, atTwoAndHalfPercent)
	}

	// Just under the limit the score is low, yet still above 0. There is no early cliff.
	metrics.http5xx = 495
	justUnderLimit := evaluateRollout(metrics).Score()
	if !(0 < justUnderLimit && justUnderLimit < atFourAndHalfPercent) {
		t.Errorf("score at 4.95%% errors (%v) must sit between 0 and 4.5%% errors (%v)", justUnderLimit, atFourAndHalfPercent)
	}

	metrics.http5xx = 500
	if atLimit := evaluateRollout(metrics).Score(); atLimit != 0 {
		t.Errorf("score at 5%% errors = %v, want 0", atLimit)
	}
}

func TestErrorsPastLimitStayAtZero(t *testing.T) {
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       80,
		totalRequests: 1000,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})

	assert.Prints(t, rollout, `
		Rollout (geometric)        0.0000
		├─ 40% Quality (harmonic)  0.9167
		│  ├─ Precision            0.9565
		│  └─ Recall               0.8800
		├─ 40% Reliability (min)   0.0000
		│  ├─ HTTP5xx              0.0000
		│  └─ ReplicaLag           0.9000
		└─ 20% P99Latency          0.7000
	`)
}

func TestLatencyFasterThanTargetEarnsNoExtraCredit(t *testing.T) {
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 1000,
		p99LatencyMs:  20,
		replicaLagMs:  10,
	})

	assert.Prints(t, rollout, `
		Rollout (geometric)        0.9259
		├─ 40% Quality (harmonic)  0.9167
		│  ├─ Precision            0.9565
		│  └─ Recall               0.8800
		├─ 40% Reliability (min)   0.9000
		│  ├─ HTTP5xx              0.9000
		│  └─ ReplicaLag           0.9000
		└─ 20% P99Latency          1.0000
	`)
}

func TestSkippingHardQueriesDoesNotPay(t *testing.T) {
	honest := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 1000,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})
	assert.Prints(t, honest, `
		Rollout (geometric)        0.8622
		├─ 40% Quality (harmonic)  0.9167
		│  ├─ Precision            0.9565
		│  └─ Recall               0.8800
		├─ 40% Reliability (min)   0.9000
		│  ├─ HTTP5xx              0.9000
		│  └─ ReplicaLag           0.9000
		└─ 20% P99Latency          0.7000
	`)

	// Leaving 450 hard queries unanswered inflates Precision and P99Latency.
	// Recall drops from 0.8800 to 0.5300 and pulls Quality and Rollout down.
	cheated := evaluateRollout(rolloutMetrics{
		answered:      550,
		correct:       530,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 1000,
		p99LatencyMs:  20,
		replicaLagMs:  10,
	})
	assert.Prints(t, cheated, `
		Rollout (geometric)        0.8235
		├─ 40% Quality (harmonic)  0.6839
		│  ├─ Precision            0.9636
		│  └─ Recall               0.5300
		├─ 40% Reliability (min)   0.9000
		│  ├─ HTTP5xx              0.9000
		│  └─ ReplicaLag           0.9000
		└─ 20% P99Latency          1.0000
	`)

	if !(cheated.Score() < honest.Score()) {
		t.Errorf("cheated rollout (%v) must score below honest rollout (%v)", cheated.Score(), honest.Score())
	}
}

func TestBrokenTrafficCountersScoreZeroAtLeafBoundary(t *testing.T) {
	noTraffic := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       0,
		totalRequests: 0,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})
	if noTraffic.Score() != 0 {
		t.Fatalf("rollout without traffic = %v, want 0", noTraffic.Score())
	}

	lostTotal := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 0,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})
	if lostTotal.Score() != 0 {
		t.Fatalf("rollout with lost request total = %v, want 0", lostTotal.Score())
	}

	negativeReset := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       -5,
		totalRequests: 0,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})
	if negativeReset.Score() != 0 {
		t.Fatalf("rollout with negative error reset = %v, want 0", negativeReset.Score())
	}
}

func TestLeafAndWeightRejectOutOfContractInputsAndSettleDust(t *testing.T) {
	for _, invalidScore := range []float64{math.NaN(), math.Inf(-1), math.Inf(1), -0.0001, 1.0001} {
		assertPanics(t, "Leaf", invalidScore, func() {
			desire.Leaf("Speed", invalidScore)
		})
	}

	negZeroLeaf := desire.Leaf("Speed", math.Copysign(0, -1))
	if negZeroLeaf.Score() != 0 || math.Signbit(negZeroLeaf.Score()) {
		t.Fatalf("Leaf(-0.0) = %v (signbit=%v), want +0", negZeroLeaf.Score(), math.Signbit(negZeroLeaf.Score()))
	}
	if got := desire.Leaf("Speed", 5e-10).Score(); got != 0 {
		t.Fatalf("Leaf(5e-10) = %g, want 0", got)
	}
	if got := desire.Leaf("Speed", 1e-9).Score(); got != 1e-9 {
		t.Fatalf("Leaf(1e-9) = %g, want 1e-9", got)
	}
	if got := desire.Leaf("Speed", 1).Score(); got != 1 {
		t.Fatalf("Leaf(1) = %g, want 1", got)
	}

	leaf := desire.Leaf("Speed", 0.80)
	for _, invalidWeight := range []float64{math.NaN(), math.Inf(-1), math.Inf(1), -0.0001, 1.01e15} {
		assertPanics(t, "Weight", invalidWeight, func() {
			desire.Weight(leaf, invalidWeight)
		})
	}

	canary := desire.Leaf("Canary", 0)
	for _, drainedWeight := range []float64{math.Copysign(0, -1), 0, 5e-7} {
		fleet := desire.WeightedGeometric("Fleet",
			desire.Weight(leaf, 1),
			desire.Weight(canary, drainedWeight),
			desire.Weighted{},
		)
		if fleet.Score() != 0.80 {
			t.Fatalf("drained weight %g altered score to %v, want 0.80", drainedWeight, fleet.Score())
		}
		if _, ok := fleet.At("Canary"); ok {
			t.Fatalf("drained weight %g must drop Canary from At", drainedWeight)
		}
	}

	microCanary := desire.WeightedGeometric("Fleet",
		desire.Weight(leaf, 1e15),
		desire.Weight(canary, 1e-6),
	)
	if _, ok := microCanary.At("Canary"); !ok || microCanary.Score() != 0 {
		t.Fatalf("active 1e-6 weight alongside 1e15 must stay in tree and absorb 0: score=%v ok=%v", microCanary.Score(), ok)
	}
}

func assertPanics(t *testing.T, fn string, input float64, call func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s(%v) did not panic", fn, input)
		}
	}()
	call()
}

func TestContinuousZeroAbsorptionAndTrafficWeights(t *testing.T) {
	precision := desire.Leaf("Precision", 0.90)
	recall := desire.Leaf("Recall", 0.40)

	assert.Prints(t, desire.Min("F", precision, recall), `
		F (min)       0.4000
		├─ Precision  0.9000
		└─ Recall     0.4000
	`)
	assert.Prints(t, desire.Harmonic("F1", precision, recall), `
		F1 (harmonic)  0.5538
		├─ Precision   0.9000
		└─ Recall      0.4000
	`)
	assert.Prints(t, desire.Geometric("G", precision, recall), `
		G (geometric)  0.6000
		├─ Precision   0.9000
		└─ Recall      0.4000
	`)

	// As one leaf approaches 0 alongside 1.0 siblings across [1e-9, 1], every combinator approaches 0 smoothly.
	healthy := desire.Leaf("Healthy", 1.0)
	for _, x := range []float64{1e-2, 1e-6, 1e-9, 0} {
		weak := desire.Leaf("Weak", x)
		h := desire.Harmonic("H", weak, healthy, healthy).Score()
		wh := desire.WeightedHarmonic("WH", desire.Weight(weak, 1), desire.Weight(healthy, 2)).Score()
		g := desire.Geometric("G", weak, healthy, healthy).Score()
		wg := desire.WeightedGeometric("WG", desire.Weight(weak, 1), desire.Weight(healthy, 2)).Score()
		if x == 0 && (h != 0 || wh != 0 || g != 0 || wg != 0) {
			t.Fatalf("zero leaf must absorb to 0: h=%g wh=%g g=%g wg=%g", h, wh, g, wg)
		}
		if !(h <= 3*x+1e-15 && wh <= 3*x+1e-15 && g <= math.Cbrt(x)+1e-12 && wg <= math.Cbrt(x)+1e-12) {
			t.Fatalf("x=%g did not approach 0 smoothly: h=%g wh=%g g=%g wg=%g", x, h, wh, g, wg)
		}
	}

	// Traffic weights normalize automatically: 400:100 requests matches 0.80:0.20 shares.
	usEast := desire.Leaf("USEast", 0.90)
	euWest := desire.Leaf("EUWest", 0.50)
	wantHarm := 1 / (0.80/0.90 + 0.20/0.50)
	wantGeom := math.Pow(0.90, 0.80) * math.Pow(0.50, 0.20)

	harmCounts := desire.WeightedHarmonic("GlobalH", desire.Weight(usEast, 400), desire.Weight(euWest, 100))
	harmShares := desire.WeightedHarmonic("GlobalH", desire.Weight(usEast, 0.80), desire.Weight(euWest, 0.20))
	if !(math.Abs(harmCounts.Score()-wantHarm) <= 1e-12 && math.Abs(harmShares.Score()-wantHarm) <= 1e-12) {
		t.Fatalf("WeightedHarmonic 400:100 (%v) vs 0.80:0.20 (%v), want %v", harmCounts.Score(), harmShares.Score(), wantHarm)
	}
	assert.Prints(t, harmCounts, `
		GlobalH (harmonic)  0.7759
		├─ 80% USEast       0.9000
		└─ 20% EUWest       0.5000
	`)

	geomCounts := desire.WeightedGeometric("GlobalG", desire.Weight(usEast, 400), desire.Weight(euWest, 100))
	geomShares := desire.WeightedGeometric("GlobalG", desire.Weight(usEast, 0.80), desire.Weight(euWest, 0.20))
	if !(math.Abs(geomCounts.Score()-wantGeom) <= 1e-12 && math.Abs(geomShares.Score()-wantGeom) <= 1e-12) {
		t.Fatalf("WeightedGeometric 400:100 (%v) vs 0.80:0.20 (%v), want %v", geomCounts.Score(), geomShares.Score(), wantGeom)
	}

	skewed := desire.WeightedGeometric("Skewed",
		desire.Weight(desire.Leaf("Canary", 0.50), 1),
		desire.Weight(usEast, 999),
	)
	assert.Prints(t, skewed, `
		Skewed (geometric)  0.8995
		├─ <1% Canary       0.5000
		└─ 99% USEast       0.9000
	`)

	halfPercent := desire.WeightedGeometric("HalfPercent",
		desire.Weight(desire.Leaf("Canary", 0.50), 1),
		desire.Weight(usEast, 199),
	)
	assert.Prints(t, halfPercent, `
		HalfPercent (geometric)  0.8974
		├─ 1% Canary             0.5000
		└─ 99% USEast            0.9000
	`)

	soleActive := desire.WeightedGeometric("Sole",
		desire.Weight(usEast, 50),
		desire.Weight(desire.Leaf("Drained", 0.00), 0),
	)
	assert.Prints(t, soleActive, `
		Sole (geometric)  0.9000
		└─ 100% USEast    0.9000
	`)

	idealFleet := desire.WeightedHarmonic("IdealFleet",
		desire.Weight(desire.Leaf("API", 1), 2),
		desire.Weight(desire.Leaf("DB", 1), 3),
		desire.Weight(desire.Leaf("Cache", 1), 1),
	)
	if idealFleet.Score() != 1 {
		t.Fatalf("all-ideal fleet = %.17f, want exact 1", idealFleet.Score())
	}
}

func TestEmptyAndSubtreeEdgeCases(t *testing.T) {
	if desire.Min("EmptyMin").Score() != 0 ||
		desire.Harmonic("EmptyHarm").Score() != 0 ||
		desire.Geometric("EmptyGeom").Score() != 0 ||
		desire.WeightedHarmonic("EmptyWH").Score() != 0 ||
		desire.WeightedGeometric("EmptyWG").Score() != 0 {
		t.Fatal("combinators with no children must score 0")
	}
	assert.Prints(t, desire.Min("EmptyMin"), `
		EmptyMin (min)  0.0000
	`)

	noActiveTraffic := desire.WeightedGeometric("Drained",
		desire.Weight(desire.Leaf("USEast", 0.90), 0),
		desire.Weight(desire.Leaf("EUWest", 0.80), 0),
	)
	if _, ok := noActiveTraffic.At("USEast"); ok {
		t.Fatal("drained region must not resolve via At")
	}
	assert.Prints(t, noActiveTraffic, `
		Drained (geometric)  0.0000
	`)

	// A zero-value Node is an unnamed leaf with score 0.0.
	var zero desire.Node
	if _, ok := zero.At("USEast"); ok {
		t.Fatal("zero Node must not match named At query")
	}
	if self, ok := zero.At(""); !ok || self.Score() != 0 {
		t.Fatalf(`zero.At("") = (%v, ok=%v), want (0, true)`, self.Score(), ok)
	}
	if got := zero.String(); got != "0.0000" {
		t.Fatalf("zero.String() = %q, want 0.0000", got)
	}

	partial := desire.WeightedGeometric("Partial",
		desire.Weight(zero, 1),
		desire.Weight(desire.Leaf("USEast", 0.90), 1),
	)
	if got, ok := partial.At("USEast"); !ok || got.Score() != 0.90 {
		t.Fatalf("named sibling next to zero Node = (%v, ok=%v), want (0.90, true)", got.Score(), ok)
	}
	assert.Prints(t, partial, `
		Partial (geometric)  0.0000
		├─ 50%               0.0000
		└─ 50% USEast        0.9000
	`)

	// Three-level nesting exercises both "│  " and "   " continuation prefixes, including unnamed branches.
	multiRegion := desire.Geometric("Global",
		desire.Min("",
			desire.Harmonic("Sub", desire.Leaf("L1", 0.90), desire.Leaf("L2", 0.80)),
			desire.Leaf("Latency", 0.50),
		),
		desire.Min("Backup", desire.Leaf("Latency", 0.90)),
	)
	if root, ok := multiRegion.At("Global"); !ok || root.Score() != multiRegion.Score() {
		t.Fatalf("At(Global) = (%v, ok=%v), want root %v", root.Score(), ok, multiRegion.Score())
	}
	if first, ok := multiRegion.At("Latency"); !ok || first.Score() != 0.50 {
		t.Fatalf("pre-order At(Latency) = (%v, ok=%v), want left-subtree 0.50", first.Score(), ok)
	}
	unnamedGroup, ok := multiRegion.At("")
	if !ok || unnamedGroup.Score() != 0.50 {
		t.Fatalf(`At("") = (%v, ok=%v), want unnamed group 0.50`, unnamedGroup.Score(), ok)
	}
	assert.Prints(t, unnamedGroup, `
		(min)              0.5000
		├─ Sub (harmonic)  0.8471
		│  ├─ L1           0.9000
		│  └─ L2           0.8000
		└─ Latency         0.5000
	`)
	assert.Prints(t, multiRegion, `
		Global (geometric)    0.6708
		├─ (min)              0.5000
		│  ├─ Sub (harmonic)  0.8471
		│  │  ├─ L1           0.9000
		│  │  └─ L2           0.8000
		│  └─ Latency         0.5000
		└─ Backup (min)       0.9000
		   └─ Latency         0.9000
	`)

	// Mutating a caller slice after construction never alters an evaluated tree.
	stages := []desire.Node{desire.Leaf("HTTP5xx", 0.90)}
	pipelineMin := desire.Min("PipelineMin", stages...)
	pipelineGeom := desire.Geometric("PipelineGeom", stages...)
	stages[0] = desire.Leaf("ReplicaLag", 0.80)
	if _, ok := pipelineMin.At("HTTP5xx"); !ok {
		t.Fatal("Min lost HTTP5xx after caller mutated input slice")
	}
	if _, ok := pipelineGeom.At("ReplicaLag"); ok {
		t.Fatal("Geometric aliased caller input slice")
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

		errors := desire.Leaf("HTTP5xx", x)
		latency := desire.Leaf("P99Latency", y)
		lag := desire.Leaf("ReplicaLag", z)
		effectiveX := errors.Score()

		// Equal weights preserve Min <= Harmonic <= Geometric inside [0, 1].
		minScore := desire.Min("Rollout", errors, latency, lag).Score()
		harmScore := desire.Harmonic("Rollout", errors, latency, lag).Score()
		geomScore := desire.Geometric("Rollout", errors, latency, lag).Score()
		for i, got := range []float64{minScore, harmScore, geomScore} {
			if math.IsNaN(got) || got < 0 || got > 1 {
				t.Fatalf("trial %d op %d out of [0, 1]: %v", trial, i, got)
			}
		}
		if minScore > harmScore || harmScore > geomScore+1e-12 {
			t.Fatalf("trial %d ordering broken: min=%.15f harm=%.15f geom=%.15f", trial, minScore, harmScore, geomScore)
		}

		// Weighted ordering preserves Min <= WeightedHarmonic <= WeightedGeometric.
		wErrors := desire.Weight(errors, w1)
		wLatency := desire.Weight(latency, w2)
		wLag := desire.Weight(lag, w3)
		wHarm := desire.WeightedHarmonic("Rollout", wErrors, wLatency, wLag).Score()
		wGeom := desire.WeightedGeometric("Rollout", wErrors, wLatency, wLag).Score()
		if minScore > wHarm || wHarm > wGeom+1e-12 {
			t.Fatalf("trial %d weighted ordering broken: min=%.15f harm=%.15f geom=%.15f", trial, minScore, wHarm, wGeom)
		}

		// Permutation invariance: reordering children preserves the score.
		if !(math.Abs(desire.Harmonic("Rollout", lag, errors, latency).Score()-harmScore) <= 1e-12) {
			t.Fatalf("trial %d Harmonic permutation drift", trial)
		}
		if !(math.Abs(desire.Geometric("Rollout", lag, errors, latency).Score()-geomScore) <= 1e-12) {
			t.Fatalf("trial %d Geometric permutation drift", trial)
		}
		if !(math.Abs(desire.WeightedHarmonic("Rollout", wLag, wErrors, wLatency).Score()-wHarm) <= 1e-12) {
			t.Fatalf("trial %d WeightedHarmonic permutation drift", trial)
		}
		if !(math.Abs(desire.WeightedGeometric("Rollout", wLag, wErrors, wLatency).Score()-wGeom) <= 1e-12) {
			t.Fatalf("trial %d WeightedGeometric permutation drift", trial)
		}

		// Monotonicity: improving one signal never lowers the parent score.
		betterErrors := desire.Leaf("HTTP5xx", min(1, x+0.05))
		wBetterErrors := desire.Weight(betterErrors, w1)
		if desire.Min("Rollout", betterErrors, latency, lag).Score() < minScore {
			t.Fatalf("trial %d Min violated monotonicity", trial)
		}
		if desire.Harmonic("Rollout", betterErrors, latency, lag).Score() < harmScore-1e-12 {
			t.Fatalf("trial %d Harmonic violated monotonicity", trial)
		}
		if desire.Geometric("Rollout", betterErrors, latency, lag).Score() < geomScore-1e-12 {
			t.Fatalf("trial %d Geometric violated monotonicity", trial)
		}
		if desire.WeightedHarmonic("Rollout", wBetterErrors, wLatency, wLag).Score() < wHarm-1e-12 {
			t.Fatalf("trial %d WeightedHarmonic violated monotonicity", trial)
		}
		if desire.WeightedGeometric("Rollout", wBetterErrors, wLatency, wLag).Score() < wGeom-1e-12 {
			t.Fatalf("trial %d WeightedGeometric violated monotonicity", trial)
		}

		// Exact idempotency: combining equal scores always yields that exact score.
		s1 := desire.Leaf("US", effectiveX)
		s2 := desire.Leaf("EU", effectiveX)
		s3 := desire.Leaf("APAC", effectiveX)
		ws1 := desire.Weight(s1, w1)
		ws2 := desire.Weight(s2, w2)
		ws3 := desire.Weight(s3, w3)
		for i, got := range []float64{
			desire.Min("Fleet", s1, s2, s3).Score(),
			desire.Harmonic("Fleet", s1, s2, s3).Score(),
			desire.Geometric("Fleet", s1, s2, s3).Score(),
			desire.WeightedHarmonic("Fleet", ws1, ws2, ws3).Score(),
			desire.WeightedGeometric("Fleet", ws1, ws2, ws3).Score(),
		} {
			if got != effectiveX {
				t.Fatalf("trial %d idempotency broken at %d: got %.17f, want %.17f", trial, i, got, effectiveX)
			}
		}
	}
}
