package main

import "testing"

func TestReduceRouterGradientBatches(t *testing.T) {
	first := RouterGradientBatch{Step: 7, Layers: map[int]RouterGradient{
		0: {Weights: []float64{1, 2}, Bias: []float64{3}},
	}}
	second := RouterGradientBatch{Step: 7, Layers: map[int]RouterGradient{
		0: {Weights: []float64{4, 5}, Bias: []float64{6}},
	}}
	merged, err := ReduceRouterGradientBatches(first, second)
	if err != nil {
		t.Fatal(err)
	}
	got := merged.Layers[0]
	if got.Weights[0] != 5 || got.Weights[1] != 7 || got.Bias[0] != 9 {
		t.Fatalf("reducción incorrecta: %+v", got)
	}
	first.Layers[0].Weights[0] = 100
	if got.Weights[0] != 5 {
		t.Fatal("la reducción comparte memoria con la entrada")
	}
}
