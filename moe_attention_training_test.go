package main

import "testing"

func TestReduceAttentionGradientBatches(t *testing.T) {
	first := AttentionGradientBatch{Step: 4, Layers: map[int]AttentionGradient{
		0: {WQ: []float64{1, 2}, WK: []float64{3}, WV: []float64{4}, WO: []float64{5}},
	}}
	second := AttentionGradientBatch{Step: 4, Layers: map[int]AttentionGradient{
		0: {WQ: []float64{6, 7}, WK: []float64{8}, WV: []float64{9}, WO: []float64{10}},
	}}
	merged, err := ReduceAttentionGradientBatches(first, second)
	if err != nil {
		t.Fatal(err)
	}
	got := merged.Layers[0]
	if got.WQ[0] != 7 || got.WQ[1] != 9 || got.WK[0] != 11 || got.WV[0] != 13 || got.WO[0] != 15 {
		t.Fatalf("reducción incorrecta: %+v", got)
	}
	first.Layers[0].WQ[0] = 100
	if got.WQ[0] != 7 {
		t.Fatal("la reducción comparte memoria con la entrada")
	}
}
