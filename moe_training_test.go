package main

import (
	"context"
	"net"
	"path/filepath"
	"testing"
)

func TestExpertShardOptimizerAppliesAdamW(t *testing.T) {
	config := MoEConfig{NumExperts: 1, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 1, NumShards: 1}
	shard := NewExpertShard(0, config, 301)
	expert := shard.Experts[0].(*DenseExpert)
	before := expert.WUp[0]
	gradient := DenseExpertGradient{WUp: make([]float64, len(expert.WUp)), WGate: make([]float64, len(expert.WGate)), WDown: make([]float64, len(expert.WDown))}
	gradient.WUp[0] = 4
	optimizer := NewExpertShardOptimizer(shard)
	optimizer.LearningRate = 0.01
	if err := optimizer.Apply(ExpertGradientBatch{Step: 1, Gradients: map[int]DenseExpertGradient{0: gradient}}); err != nil {
		t.Fatal(err)
	}
	if optimizer.Step != 1 || expert.WUp[0] == before {
		t.Fatalf("el optimizer no actualizó el experto: step=%d before=%v after=%v", optimizer.Step, before, expert.WUp[0])
	}
	if err := optimizer.Apply(ExpertGradientBatch{Step: 1, Gradients: map[int]DenseExpertGradient{0: gradient}}); err == nil {
		t.Fatal("se aceptó un step repetido")
	}
}

func TestRPCTransportAppliesGradients(t *testing.T) {
	config := MoEConfig{NumExperts: 1, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 1, NumShards: 1}
	shard := NewExpertShard(0, config, 302)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	go func() { _ = ServeExpertShard(listener, shard) }()
	transport, err := DialRPCShards(map[int]string{0: listener.Addr().String()})
	if err != nil {
		t.Fatal(err)
	}
	defer transport.Close()
	expert := shard.Experts[0].(*DenseExpert)
	gradient := DenseExpertGradient{WUp: make([]float64, len(expert.WUp)), WGate: make([]float64, len(expert.WGate)), WDown: make([]float64, len(expert.WDown))}
	gradient.WUp[0] = 1
	before := expert.WUp[0]
	if err := transport.ApplyGradients(context.Background(), map[int]ExpertGradientBatch{0: {Step: 1, Gradients: map[int]DenseExpertGradient{0: gradient}}}); err != nil {
		t.Fatal(err)
	}
	if expert.WUp[0] == before {
		t.Fatal("el worker RPC no aplicó el gradiente")
	}
}

func TestMoEOptimizerStateRoundTrip(t *testing.T) {
	config := MoEConfig{NumExperts: 1, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 1, NumShards: 1}
	shard := NewExpertShard(0, config, 303)
	optimizer := NewExpertShardOptimizer(shard)
	expert := shard.Experts[0].(*DenseExpert)
	gradient := DenseExpertGradient{WUp: make([]float64, len(expert.WUp)), WGate: make([]float64, len(expert.WGate)), WDown: make([]float64, len(expert.WDown))}
	gradient.WUp[0] = 1
	if err := optimizer.Apply(ExpertGradientBatch{Step: 3, Gradients: map[int]DenseExpertGradient{0: gradient}}); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "optimizer.gob")
	if err := SaveMoEOptimizerState(path, map[int]*ExpertShardOptimizer{0: optimizer}); err != nil {
		t.Fatal(err)
	}
	restored, err := LoadMoEOptimizerState(path, map[int]*ExpertShard{0: shard})
	if err != nil {
		t.Fatal(err)
	}
	if restored[0].Step != optimizer.Step || len(restored[0].Moments[0].FirstUp) != len(expert.WUp) {
		t.Fatalf("estado AdamW no restaurado: %+v", restored[0])
	}
}
