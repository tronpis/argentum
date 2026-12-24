package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDistributedMoECheckpointRoundTrip(t *testing.T) {
	config := testLocalMoEConfig()
	model, err := NewTransformerLMWithMoE(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}, 1, 8, config, 201)
	if err != nil {
		t.Fatal(err)
	}
	directory := filepath.Join(t.TempDir(), "checkpoint")
	if err := SaveDistributedMoECheckpoint(directory, model); err != nil {
		t.Fatal(err)
	}
	loaded, manifest, err := LoadDistributedMoECheckpoint(directory)
	if err != nil {
		t.Fatal(err)
	}
	if manifest.NumShards != 1 || len(manifest.Files) != 2 {
		t.Fatalf("manifest inesperado: %+v", manifest)
	}
	original := model.Forward(model.Tokenizer.Encode("abc"))
	restored := loaded.Forward(loaded.Tokenizer.Encode("abc"))
	if len(original) != len(restored) {
		t.Fatalf("longitud distinta: %d != %d", len(original), len(restored))
	}
	for i := range original {
		for d := range original[i] {
			if original[i][d] != restored[i][d] {
				t.Fatalf("salida restaurada distinta en %d/%d: %g != %g", i, d, original[i][d], restored[i][d])
			}
		}
	}
}

func TestDistributedMoECheckpointRejectsCorruption(t *testing.T) {
	model, err := NewTransformerLMWithMoE(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, testLocalMoEConfig(), 202)
	if err != nil {
		t.Fatal(err)
	}
	directory := filepath.Join(t.TempDir(), "checkpoint")
	if err := SaveDistributedMoECheckpoint(directory, model); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(directory, "shard-0000.gob")
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	data[0] ^= 0xff
	if err := os.WriteFile(file, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadDistributedMoECheckpoint(directory); err == nil {
		t.Fatal("se aceptó un shard corrupto")
	}
}
