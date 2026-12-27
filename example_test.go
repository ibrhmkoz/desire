package desire_test

import (
	"fmt"

	"github.com/ibrhmkoz/desire"
)

func Example() {
	evaluate := func(accuracy, coverage, speed float64) desire.Node {
		quality := desire.Harmonic("Quality",
			desire.Leaf("Accuracy", accuracy),
			desire.Leaf("Coverage", coverage),
		)
		return desire.WeightedGeometric(
			"D",
			desire.Weight(quality, 4),
			desire.Weight(desire.Leaf("Speed", speed), 1),
		)
	}

	honest := evaluate(0.92, 0.85, 0.70)
	cheated := evaluate(0.94, 0.52, 0.95) // skips hard inputs to inflate Speed

	honestQuality, _ := honest.At("Quality")
	cheatedQuality, _ := cheated.At("Quality")
	fmt.Printf("honest:  %.4f (quality %.4f)\n", honest.Score(), honestQuality.Score())
	fmt.Printf("cheated: %.4f (quality %.4f)\n", cheated.Score(), cheatedQuality.Score())
	// Output:
	// honest:  0.8434 (quality 0.8836)
	// cheated: 0.7181 (quality 0.6696)
}
