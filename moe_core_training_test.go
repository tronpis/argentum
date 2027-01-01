package main

import "testing"

func TestReduceEmbeddingRMSNormGradientBatches(t *testing.T) {
	first := EmbeddingRMSNormGradientBatch{Step: 3, Embeddings: []float64{1, 2}, Norms: map[string][]float64{"stack": {3, 4}}}
	second := EmbeddingRMSNormGradientBatch{Step: 3, Embeddings: []float64{5, 6}, Norms: map[string][]float64{"stack": {7, 8}}}
	merged, err := ReduceEmbeddingRMSNormGradientBatches(first, second)
	if err != nil {
		t.Fatal(err)
	}
	if merged.Embeddings[0] != 6 || merged.Embeddings[1] != 8 || merged.Norms["stack"][0] != 10 || merged.Norms["stack"][1] != 12 {
		t.Fatalf("reducción incorrecta: %+v", merged)
	}
	first.Embeddings[0] = 100
	if merged.Embeddings[0] != 6 {
		t.Fatal("la reducción comparte memoria con la entrada")
	}
}
