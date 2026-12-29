# merit

Composable `[0, 1]` score trees for Go (`0` = unacceptable, `1` = ideal). Strong signals never mask a broken one. Zero runtime dependencies.

[![Go Reference](https://pkg.go.dev/badge/github.com/ibrhmkoz/merit.svg)](https://pkg.go.dev/github.com/ibrhmkoz/merit)

```sh
go get github.com/ibrhmkoz/merit
```

## Example

Map each raw signal and its red-line cliff to `[0, 1]` once at the `Leaf` boundary. Compose them into a tree you can query at any branch.

```go
func httpErrors(rate float64) merit.Node {
    if math.IsNaN(rate) || rate < 0 || rate > 0.05 { // Red line lives at the leaf boundary.
        return merit.Leaf("HTTP5xx", 0)
    }
    return merit.Leaf("HTTP5xx", math.Exp(-rate/0.02))
}

quality := merit.Harmonic("Quality",
    merit.Leaf("Accuracy", 0.92),
    merit.Leaf("Coverage", 0.85),
)

m := merit.WeightedGeometric("M",
    merit.Weight(quality, 4),
    merit.Weight(merit.Leaf("Speed", 0.70), 1),
)

fmt.Println(m)
```

```text
M (geometric): 0.8434
├─ 80% Quality (harmonic): 0.8836
│  ├─ Accuracy: 0.9200
│  └─ Coverage: 0.8500
└─ 20% Speed: 0.7000
```

## Design

### 1. Flat Trees, One Boundary

Different signals speak different units. Latency uses milliseconds, error rates use ratios, and retries use counts. Every node in `merit` speaks one unit (`[0, 1]` Harrington desirability, where `0` is unacceptable and `1` is ideal). The root score is your figure of merit (one summary number for comparing runs or rollouts).

Keep raw measurements and red lines inside `Leaf` constructors. Do not split a tree into taxonomy folders like `Guardrails` vs. `Utility`. Every branch must express a real trade-off.

```text
No (taxonomy folders, duplicate reads):       Yes (flat tree, one leaf per signal):

M                                             M (geometric)
├─ Guardrails                                 ├─ Quality (harmonic)
│  ├─ HTTP5xxRedLine                          │  ├─ Accuracy  (red line + curve)
│  └─ LatencyRedLine                          │  └─ Coverage  (red line + curve)
└─ Utility                                    └─ Speed        (red line + curve)
   ├─ HTTP5xxScore
   └─ LatencyScore
```

### 2. Only Three Combinators

Like Dijkstra banning `GOTO`, `merit` removes operators that silently break composition. Every combinator obeys two invariants.

1. **Idempotent.** `op(x, ..., x) = x`. Adding children never shrinks or inflates the scale.
2. **Continuously zero-absorbing.** As any active child approaches `0`, the result smoothly approaches `0`. `0` is not a magic sentinel. It is the continuous bottom of `[0, 1]`.

Only three trade-offs remain.

| Combinator | Trade-off | `(0.90, 0.40)` | Use when |
| :--- | :--- | :---: | :--- |
| `Min` | Strict floor | `0.4000` | The weakest child sets the score. |
| `Harmonic` / `WeightedHarmonic` | Bottleneck, smooth gradient | `0.5538` | Precision/recall pairs (F1), flat rollout trees where one bad signal must stand out. |
| `Geometric` / `WeightedGeometric` | Proportional (constant elasticity) | `0.6000` | Distinct axes like Quality vs. Speed. A 10% drop has the same relative cost everywhere. |

Weights live in `[0, 1e15]` and normalize automatically (`4:1` equals `0.80:0.20`). Zero and sub-`1e-6` weights drop out cleanly. Out-of-range scores or weights panic immediately.

#### Excluded on Purpose

| Excluded | Concrete failure | Why it is gone |
| :--- | :--- | :--- |
| `Product` | Ten healthy `0.90` leaves -> `0.90^10 = 0.35` | Not idempotent. Adding a leaf shrinks every existing score. |
| `Max` | `Max(1.0, 0.0) = 1.0` | 1-veto hides broken siblings. Put fallback checks inside a `Leaf`. |
| `Arithmetic` | `(0.00, 1, 1, 1, 1) = 0.80` | Masks an unacceptable child. Use a positive `Leaf` floor (e.g. `0.05`) for soft penalties. |
| `Power(p)` | `p = -0.43` vs. `p = +0.01` | Arbitrary knobs invite overfitting and hide where zero-absorption ends. |

Degradation on `(x, 1, 1, 1, 1)` as one leaf approaches `0`:

| Operator | `x = 0.01` | `x = 0.0001` | `x = 0.00` |
| :--- | :---: | :---: | :---: |
| `Min` | `0.010` | `0.0001` | `0.000` |
| `Harmonic` | `0.048` | `0.0005` | `0.000` |
| `Geometric` | `0.398` | `0.1585` | `0.000` |
| `Arithmetic` *(excluded)* | `0.802` | `0.8000` | `0.800` |

### 3. Test Your Metric Like Software

Every metric invites gaming (Goodhart's law). Test your evaluation tree against adversarial inputs before trusting it.

- **Adversarial attacks.** Skip hard inputs to look fast. Relabel failures as timeouts. Assert `evaluate(honest).Score() > evaluate(cheated).Score()`.
- **Golden pairs.** Pick `(better, worse)` runs where human judgment is certain. Assert `evaluate(better).Score() > evaluate(worse).Score()`.
- **Boundaries and jitter.** Assert behavior on `0`, `NaN`, `Inf`, negative inputs, and small timing noise.
- **Tree snapshots.** Assert on `node.String()` to see every leaf score, combinator, and normalized weight at a glance.

## License

MIT
