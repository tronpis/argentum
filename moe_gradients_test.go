package main

import "testing"

func TestBuildMoEGradientBatchesExtractsActiveExperts(t *testing.T) {
	model, err := NewTransformerLMWithMoE(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, testLocalMoEConfig(), 401)
	if err != nil {
		t.Fatal(err)
	}
	loss, batches, err := model.BuildMoEGradientBatches(model.Tokenizer.Encode("abc"), 7)
	if err != nil {
		t.Fatal(err)
	}
	if loss <= 0 || len(batches) == 0 {
		t.Fatalf("backward MoE no produjo resultados: loss=%v batches=%v", loss, batches)
	}
	batch := batches[0]
	if batch.Step != 7 || len(batch.Gradients) == 0 {
		t.Fatalf("batch inválido: %+v", batch)
	}
	for expertID, gradient := range batch.Gradients {
		if len(gradient.WUp) == 0 || expertID < 0 || expertID >= 2 {
			t.Fatalf("gradiente de experto inválido: %d %+v", expertID, gradient)
		}
	}
}

func TestReduceExpertGradientBatchesSumsWithoutAliasing(t *testing.T) {
	first := map[int]ExpertGradientBatch{0: {Step: 3, Gradients: map[int]DenseExpertGradient{1: {WUp: []float64{1, 2}, WGate: []float64{3}, WDown: []float64{4}}}}}
	second := map[int]ExpertGradientBatch{0: {Step: 3, Gradients: map[int]DenseExpertGradient{1: {WUp: []float64{5, 6}, WGate: []float64{7}, WDown: []float64{8}}}}}
	combined, err := ReduceExpertGradientBatches(first, second)
	if err != nil {
		t.Fatal(err)
	}
	gradient := combined[0].Gradients[1]
	if gradient.WUp[0] != 6 || gradient.WUp[1] != 8 || gradient.WGate[0] != 10 || gradient.WDown[0] != 12 {
		t.Fatalf("reducción incorrecta: %+v", gradient)
	}
	first[0].Gradients[1].WUp[0] = 100
	if gradient.WUp[0] != 6 {
		t.Fatal("la reducción comparte slices con la entrada")
	}
}
