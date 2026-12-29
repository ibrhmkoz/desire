package merit_test

import (
	"fmt"

	"github.com/ibrhmkoz/merit"
)

func Example() {
	evaluate := func(accuracy, coverage, speed float64) merit.Node {
		quality := merit.Harmonic("Quality",
			merit.Leaf("Accuracy", accuracy),
			merit.Leaf("Coverage", coverage),
		)
		return merit.WeightedGeometric(
			"M",
			merit.Weight(quality, 4),
			merit.Weight(merit.Leaf("Speed", speed), 1),
		)
	}

	honest := evaluate(0.92, 0.85, 0.70)
	cheated := evaluate(0.94, 0.52, 0.95) // skips hard inputs to inflate Speed

	fmt.Println(honest)
	fmt.Println()
	fmt.Println(cheated)
	// Output:
	// M (geometric): 0.8434
	// ├─ 80% Quality (harmonic): 0.8836
	// │  ├─ Accuracy: 0.9200
	// │  └─ Coverage: 0.8500
	// └─ 20% Speed: 0.7000
	//
	// M (geometric): 0.7181
	// ├─ 80% Quality (harmonic): 0.6696
	// │  ├─ Accuracy: 0.9400
	// │  └─ Coverage: 0.5200
	// └─ 20% Speed: 0.9500
}
