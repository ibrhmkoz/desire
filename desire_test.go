package desire_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ibrhmkoz/desire"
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
	errorRate := m.http5xx / m.totalRequests
	quality := desire.Harmonic("Quality",
		desire.Leaf("Precision", m.correct/m.answered),
		desire.Leaf("Recall", m.correct/m.totalQueries),
	)
	reliability := desire.Min("Reliability",
		desire.Leaf("HTTP5xx", 1-errorRate/0.05),
		desire.Leaf("ReplicaLag", 1-m.replicaLagMs/100),
	)
	latency := desire.Leaf("P99Latency", (500-m.p99LatencyMs)/450)

	return desire.WeightedGeometric("Rollout",
		desire.Weight(quality, 4),
		desire.Weight(reliability, 4),
		desire.Weight(latency, 2),
	)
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

	// Precision is 880/920 = 0.957. Recall is 880/1000 = 0.88. Their harmonic mean is 0.917.
	if quality, ok := rollout.At("Quality"); !ok || !(math.Abs(quality.Score()-0.917) <= 1e-3) {
		t.Errorf("Quality = (%v, ok=%v), want 0.917", quality.Score(), ok)
	}
	// 0.5% errors use a tenth of the 5% limit. 10ms lag uses a tenth of the 100ms limit.
	if reliability, ok := rollout.At("Reliability"); !ok || !(math.Abs(reliability.Score()-0.90) <= 1e-12) {
		t.Errorf("Reliability = (%v, ok=%v), want 0.90", reliability.Score(), ok)
	}
	// 185ms sits 70% of the way from 500ms (score 0) to 50ms (score 1).
	if latency, ok := rollout.At("P99Latency"); !ok || !(math.Abs(latency.Score()-0.70) <= 1e-12) {
		t.Errorf("P99Latency = (%v, ok=%v), want 0.70", latency.Score(), ok)
	}
	// 0.917^0.4 * 0.90^0.4 * 0.70^0.2 = 0.862.
	if !(math.Abs(rollout.Score()-0.862) <= 1e-3) {
		t.Errorf("Rollout = %v, want 0.862", rollout.Score())
	}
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

	// Just under the limit the score is low but still above 0. There is no early cliff.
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
	// 8% errors give a raw score of 1 - 0.08/0.05 = -0.60.
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       80,
		totalRequests: 1000,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})

	if errors, ok := rollout.At("HTTP5xx"); !ok || errors.Name() != "HTTP5xx" || errors.Score() != 0 {
		t.Fatalf("At(HTTP5xx) = (%q, %v, ok=%v), want (HTTP5xx, 0, true)", errors.Name(), errors.Score(), ok)
	}
}

func TestLatencyFasterThanTargetEarnsNoExtraCredit(t *testing.T) {
	// 20ms beats the 50ms target. The raw score is (500-20)/450 = 1.07.
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 1000,
		p99LatencyMs:  20,
		replicaLagMs:  10,
	})

	if latency, ok := rollout.At("P99Latency"); !ok || latency.Score() != 1 {
		t.Fatalf("P99Latency at 20ms = (%v, ok=%v), want 1", latency.Score(), ok)
	}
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

	// This candidate leaves 450 hard queries unanswered. It looks faster (20ms) and more precise (0.957 -> 0.964).
	// Recall falls from 0.88 to 0.53 and gives it away.
	cheated := evaluateRollout(rolloutMetrics{
		answered:      550,
		correct:       530,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 1000,
		p99LatencyMs:  20,
		replicaLagMs:  10,
	})

	honestQuality, honestOK := honest.At("Quality")
	cheatedQuality, cheatedOK := cheated.At("Quality")
	if !honestOK || !cheatedOK || !(cheatedQuality.Score() < honestQuality.Score()) {
		t.Errorf("cheated Quality (%v, ok=%v) must drop below honest Quality (%v, ok=%v)",
			cheatedQuality.Score(), cheatedOK, honestQuality.Score(), honestOK)
	}
	if !(cheated.Score() < honest.Score()) {
		t.Errorf("cheated rollout (%v) must score below honest rollout (%v)", cheated.Score(), honest.Score())
	}
}

func TestNoTrafficScoresZero(t *testing.T) {
	// 0 errors / 0 requests is NaN. No evidence of health must not count as healthy.
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       0,
		totalRequests: 0,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})

	if rollout.Score() != 0 {
		t.Fatalf("rollout without traffic = %v, want 0", rollout.Score())
	}
}

func TestErrorsWithLostRequestTotalScoreZero(t *testing.T) {
	// The request counter was lost. 5 errors / 0 requests is +Inf, which makes the raw score -Inf.
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       5,
		totalRequests: 0,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})

	if rollout.Score() != 0 {
		t.Fatalf("rollout with lost request total = %v, want 0", rollout.Score())
	}
}

func TestNegativeErrorCountClampsToOne(t *testing.T) {
	// A counter reset can make the error delta negative. -5 errors / 0 requests is -Inf.
	// The raw score is then +Inf.
	rollout := evaluateRollout(rolloutMetrics{
		answered:      920,
		correct:       880,
		totalQueries:  1000,
		http5xx:       -5,
		totalRequests: 0,
		p99LatencyMs:  185,
		replicaLagMs:  10,
	})

	if errors, ok := rollout.At("HTTP5xx"); !ok || errors.Score() != 1 {
		t.Fatalf("HTTP5xx after counter reset = (%v, ok=%v), want 1", errors.Score(), ok)
	}
}

func TestContinuousZeroAbsorptionAndTrafficWeights(t *testing.T) {
	// On (0.90, 0.40), Min follows the floor, Harmonic bends toward the bottleneck, and Geometric balances ratios.
	precision := desire.Leaf("Precision", 0.90)
	recall := desire.Leaf("Recall", 0.40)

	if got := desire.Min("F", precision, recall).Score(); !(math.Abs(got-0.40) <= 1e-12) {
		t.Errorf("Min(0.90, 0.40) = %.6f, want 0.40", got)
	}
	if got := desire.Harmonic("F1", precision, recall).Score(); !(math.Abs(got-2*0.90*0.40/1.30) <= 1e-12) {
		t.Errorf("Harmonic(0.90, 0.40) = %.6f, want %.6f", got, 2*0.90*0.40/1.30)
	}
	if got := desire.Geometric("G", precision, recall).Score(); !(math.Abs(got-0.60) <= 1e-12) {
		t.Errorf("Geometric(0.90, 0.40) = %.6f, want 0.60", got)
	}

	// As one leaf approaches 0 alongside 1.0 siblings, every combinator approaches 0 continuously.
	healthy := desire.Leaf("Healthy", 1.0)
	for _, x := range []float64{1e-2, 1e-6, 1e-12, 0} {
		weak := desire.Leaf("Weak", x)
		h := desire.Harmonic("H", weak, healthy, healthy).Score()
		wh := desire.WeightedHarmonic("WH", desire.Weight(weak, 1), desire.Weight(healthy, 2)).Score()
		g := desire.Geometric("G", weak, healthy, healthy).Score()
		wg := desire.WeightedGeometric("WG", desire.Weight(weak, 1), desire.Weight(healthy, 2)).Score()
		if !(h <= 3*x+1e-15 && wh <= 3*x+1e-15 && g <= math.Cbrt(x)+1e-12 && wg <= math.Cbrt(x)+1e-12) {
			t.Fatalf("x=%g did not approach 0 smoothly: h=%g wh=%g g=%g wg=%g", x, h, wh, g, wg)
		}
	}

	// Traffic weights normalize automatically: 400:100 requests matches 0.80:0.20 shares.
	usEast := desire.Leaf("USEast", 0.90)
	euWest := desire.Leaf("EUWest", 0.50)
	wantHarm := 1 / (0.80/0.90 + 0.20/0.50)
	wantGeom := math.Pow(0.90, 0.80) * math.Pow(0.50, 0.20)

	harmCounts := desire.WeightedHarmonic("GlobalH", desire.Weight(usEast, 400), desire.Weight(euWest, 100)).Score()
	harmShares := desire.WeightedHarmonic("GlobalH", desire.Weight(usEast, 0.80), desire.Weight(euWest, 0.20)).Score()
	if !(math.Abs(harmCounts-wantHarm) <= 1e-12 && math.Abs(harmShares-wantHarm) <= 1e-12) {
		t.Fatalf("WeightedHarmonic 400:100 (%v) vs 0.80:0.20 (%v), want %v", harmCounts, harmShares, wantHarm)
	}

	geomCounts := desire.WeightedGeometric("GlobalG", desire.Weight(usEast, 400), desire.Weight(euWest, 100)).Score()
	geomShares := desire.WeightedGeometric("GlobalG", desire.Weight(usEast, 0.80), desire.Weight(euWest, 0.20)).Score()
	if !(math.Abs(geomCounts-wantGeom) <= 1e-12 && math.Abs(geomShares-wantGeom) <= 1e-12) {
		t.Fatalf("WeightedGeometric 400:100 (%v) vs 0.80:0.20 (%v), want %v", geomCounts, geomShares, wantGeom)
	}

	// Non-positive and non-finite traffic weights drop that region out of the tree.
	canary := desire.Harmonic("Canary",
		desire.Leaf("CanaryErrors", 0),
		desire.Leaf("CanaryLag", 0),
	)
	for _, inactiveTraffic := range []float64{0, -10, math.NaN(), math.Inf(1), math.Inf(-1)} {
		fleetH := desire.WeightedHarmonic("FleetH",
			desire.Weight(usEast, 400),
			desire.Weight(euWest, 100),
			desire.Weight(canary, inactiveTraffic),
		)
		if !(math.Abs(fleetH.Score()-wantHarm) <= 1e-12) {
			t.Fatalf("inactive weight %v skewed WeightedHarmonic to %v, want %v", inactiveTraffic, fleetH.Score(), wantHarm)
		}
		if _, ok := fleetH.At("Canary"); ok {
			t.Fatalf("dropped Canary (weight %v) must not appear in At", inactiveTraffic)
		}
		if _, ok := fleetH.At("CanaryLag"); ok {
			t.Fatalf("descendants of dropped Canary (weight %v) must not appear in At", inactiveTraffic)
		}

		fleetG := desire.WeightedGeometric("FleetG",
			desire.Weight(usEast, 400),
			desire.Weight(euWest, 100),
			desire.Weight(canary, inactiveTraffic),
		)
		if !(math.Abs(fleetG.Score()-wantGeom) <= 1e-12) {
			t.Fatalf("inactive weight %v skewed WeightedGeometric to %v, want %v", inactiveTraffic, fleetG.Score(), wantGeom)
		}
	}
	if lag, ok := canary.At("CanaryLag"); !ok || lag.Score() != 0 {
		t.Fatalf("canary.At(CanaryLag) = (%v, ok=%v), want (0, true)", lag.Score(), ok)
	}

	// When a positive weight is so small relative to siblings (1e-200 vs 1e200) that its float64 share
	// rounds to 0, x=0 behaves continuously with x=1e-300 (0.90) instead of snapping to 0.
	nearZeroCanary := desire.Leaf("Canary", 1e-300)
	zeroCanary := desire.Leaf("Canary", 0)
	nearZeroG := desire.WeightedGeometric("FleetG", desire.Weight(nearZeroCanary, 1e-200), desire.Weight(usEast, 1e200)).Score()
	zeroG := desire.WeightedGeometric("FleetG", desire.Weight(zeroCanary, 1e-200), desire.Weight(usEast, 1e200)).Score()
	if !(math.Abs(nearZeroG-0.90) <= 1e-12 && math.Abs(zeroG-0.90) <= 1e-12) {
		t.Fatalf("underflowed weight created discontinuity at 0: x=1e-300 -> %v, x=0 -> %v", nearZeroG, zeroG)
	}
	zeroNode := desire.WeightedHarmonic("FleetH", desire.Weight(zeroCanary, 1e-200), desire.Weight(usEast, 1e200))
	if !(math.Abs(zeroNode.Score()-0.90) <= 1e-12) {
		t.Fatalf("WeightedHarmonic underflowed weight at x=0 -> %v, want 0.90", zeroNode.Score())
	}
	if _, ok := zeroNode.At("Canary"); ok {
		t.Fatal("weight whose normalized share underflowed to 0 must be dropped from At")
	}

	// Huge finite weights and subnormal positive scores stay finite without overflow.
	lowA := desire.Leaf("RegionA", 0.10)
	lowB := desire.Leaf("RegionB", 0.10)
	if got := desire.WeightedHarmonic("HugeH", desire.Weight(lowA, 1e308), desire.Weight(lowB, 1e308)).Score(); got != 0.10 {
		t.Fatalf("WeightedHarmonic huge weights = %.16f, want 0.10", got)
	}
	if got := desire.WeightedGeometric("HugeG", desire.Weight(lowA, 1e308), desire.Weight(lowB, 1e308)).Score(); got != 0.10 {
		t.Fatalf("WeightedGeometric huge weights = %.16f, want 0.10", got)
	}

	tiny1 := desire.Leaf("Tail1", 1e-310)
	tiny2 := desire.Leaf("Tail2", 2e-310)
	if got := desire.Harmonic("Subnormal", tiny1, tiny2).Score(); !(got >= 1e-310 && got <= 2e-310) {
		t.Fatalf("Harmonic on subnormal scores overflowed reciprocals: got %g", got)
	}

	// All-1.0 leaves stay exact 1.0 across non-power-of-two weight denominators.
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

	noActiveTraffic := desire.WeightedGeometric("Drained",
		desire.Weight(desire.Leaf("USEast", 0.90), 0),
		desire.Weight(desire.Leaf("EUWest", 0.80), -1),
	)
	if noActiveTraffic.Score() != 0 {
		t.Fatalf("all-drained weights must score 0, got %v", noActiveTraffic.Score())
	}
	if _, ok := noActiveTraffic.At("USEast"); ok {
		t.Fatal("drained region must not resolve via At")
	}

	// A zero-value Node is an unnamed leaf with score 0.0.
	var zero desire.Node
	if _, ok := zero.At("USEast"); ok {
		t.Fatal("zero Node must not match named At query")
	}
	if self, ok := zero.At(""); !ok || self.Score() != 0 {
		t.Fatalf(`zero.At("") = (%v, ok=%v), want (0, true)`, self.Score(), ok)
	}
	partial := desire.WeightedGeometric("Partial",
		desire.Weight(zero, 1),
		desire.Weight(desire.Leaf("USEast", 0.90), 1),
	)
	if partial.Score() != 0 {
		t.Fatalf("branch with active 0.0 child = %v, want 0", partial.Score())
	}
	if got, ok := partial.At("USEast"); !ok || got.Score() != 0.90 {
		t.Fatalf("named sibling next to zero Node = (%v, ok=%v), want (0.90, true)", got.Score(), ok)
	}

	// At traverses pre-order (root, then left subtree before right sibling), including through unnamed groupings.
	multiRegion := desire.Geometric("Global",
		desire.Min("", desire.Leaf("Latency", 0.50)),
		desire.Leaf("Latency", 0.90),
	)
	if root, ok := multiRegion.At("Global"); !ok || root.Score() != multiRegion.Score() {
		t.Fatalf("At(Global) = (%v, ok=%v), want root %v", root.Score(), ok, multiRegion.Score())
	}
	if first, ok := multiRegion.At("Latency"); !ok || first.Score() != 0.50 {
		t.Fatalf("pre-order At(Latency) = (%v, ok=%v), want left-subtree 0.50", first.Score(), ok)
	}
	if unnamedGroup, ok := multiRegion.At(""); !ok || unnamedGroup.Score() != 0.50 {
		t.Fatalf(`At("") = (%v, ok=%v), want unnamed group 0.50`, unnamedGroup.Score(), ok)
	}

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

		// Exact idempotency: combining equal scores x always yields exact x.
		s1 := desire.Leaf("US", x)
		s2 := desire.Leaf("EU", x)
		s3 := desire.Leaf("APAC", x)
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
			if got != x {
				t.Fatalf("trial %d idempotency broken at %d: got %.17f, want %.17f", trial, i, got, x)
			}
		}
	}
}
