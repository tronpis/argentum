package main

import (
	"math"
	"testing"
)

func TestTransformerConfigRejectsIncompatibleDimensions(t *testing.T) {
	cases := []struct {
		name   string
		config AttentionConfig
	}{
		{name: "dimension not divisible by heads", config: AttentionConfig{Dim: 5, Heads: 2, KVHeads: 1}},
		{name: "kv heads do not divide query heads", config: AttentionConfig{Dim: 8, Heads: 4, KVHeads: 3}},
		{name: "zero heads", config: AttentionConfig{Dim: 8, Heads: 0, KVHeads: 1}},
		{name: "zero dimension", config: AttentionConfig{Dim: 0, Heads: 1, KVHeads: 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewTransformerLM(tc.config, 1, 8, 1); err == nil {
				t.Fatal("se esperaba un error de configuración")
			}
		})
	}
}

func TestTransformerConfigDefaultsKVHeads(t *testing.T) {
	model, err := NewTransformerLM(AttentionConfig{Dim: 8, Heads: 4}, 1, 16, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got := model.Stack.Blocks[0].Attention.Config.KVHeads; got != 4 {
		t.Fatalf("kv-heads por defecto = %d, se esperaba 4", got)
	}
	if err := model.Validate(); err != nil {
		t.Fatalf("modelo inicial válido rechazado: %v", err)
	}
}

func TestTransformerLMValidateRejectsCorruptCheckpoint(t *testing.T) {
	model, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, 3)
	if err != nil {
		t.Fatal(err)
	}
	model.VocabSize++
	if err := model.Validate(); err == nil {
		t.Fatal("se esperaba rechazar el tamaño de vocabulario inconsistente")
	}
}

func TestTransformerLMValidateRejectsNonFiniteWeights(t *testing.T) {
	model, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, 4)
	if err != nil {
		t.Fatal(err)
	}
	model.Stack.Blocks[0].Attention.WQ[0] = math.NaN()
	if err := model.Validate(); err == nil {
		t.Fatal("se esperaba rechazar un peso NaN")
	}
}

func TestBPETokenizerValidateChecksMergeContents(t *testing.T) {
	tokenizer := TrainBPETokenizer("abababab", 258)
	if len(tokenizer.Merges) == 0 {
		t.Fatal("el ejemplo debía producir al menos una combinación")
	}
	tokenizer.Vocab[256][0] ^= 0xff
	if err := tokenizer.Validate(); err == nil {
		t.Fatal("se esperaba rechazar un token que no coincide con la regla BPE")
	}
}
