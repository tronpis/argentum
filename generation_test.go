package main

import (
	"context"
	"math"
	"testing"
)

func TestGenerateContextRejectsNonFiniteLogits(t *testing.T) {
	model, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, 10)
	if err != nil {
		t.Fatal(err)
	}
	model.Embeddings[0] = math.NaN()
	if _, err := model.GenerateContext(context.Background(), "a", 1, 0.8, 1); err == nil {
		t.Fatal("se esperaba un error al generar logits no finitos")
	}
}

func TestGenerateContextHandlesVeryLowTemperature(t *testing.T) {
	model, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, 11)
	if err != nil {
		t.Fatal(err)
	}
	generated, err := model.GenerateContext(context.Background(), "hola", 2, math.SmallestNonzeroFloat64, 2)
	if err != nil {
		t.Fatalf("la temperatura positiva extrema debe ser estable: %v", err)
	}
	if len(generated) == 0 {
		t.Fatal("la generación no devolvió texto")
	}
}

func TestRotaryEmbeddingDefaultsInvalidBase(t *testing.T) {
	for _, base := range []float64{0, 1, math.NaN(), math.Inf(1)} {
		if got := NewRotaryEmbedding(base).Base; got != 10000 {
			t.Fatalf("base %v produjo %v; se esperaba 10000", base, got)
		}
	}
}
