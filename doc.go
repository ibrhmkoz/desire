// Package merit composes [0, 1] scores into a queryable tree where strong signals never mask a broken one.
//
// Different signals speak different units. Latency arrives in milliseconds, error rates in percent, and counts in integers.
// Map each raw signal and its red-line cliff to [0, 1] once at the [Leaf] boundary.
// Here 0 means unacceptable and 1 means ideal. The rest of the tree sees only [0, 1] scores.
//
// Build a figure of merit (one summary score for comparing runs or rollouts) from small composable nodes instead of one monolith.
// Keep the tree flat. Skip folder nodes that only group names without a real trade-off.
//
//	m := merit.WeightedGeometric("M",
//		merit.Weight(merit.Harmonic("Quality", merit.Leaf("Accuracy", 0.92), merit.Leaf("Coverage", 0.85)), 4),
//		merit.Weight(merit.Leaf("Speed", 0.70), 1),
//	)
//
// Every combinator is idempotent. Combining equal scores x always yields x.
// Cumulative operators like Product are excluded because adding a child shrinks every score.
// Masking operators like Max and Arithmetic are excluded because one high score hides a broken sibling.
//
// Only three trade-offs remain. [Min] enforces a strict floor. [Harmonic] highlights bottlenecks. [Geometric] balances proportional axes.
// Treat the composed metric like software and test that adversarial runs score lower than honest runs.
package merit
