package main

import (
	"path/filepath"
	"testing"
)

func TestMoEParameterShardPlan(t *testing.T) {
	config := MoEConfig{NumExperts: 5, ExpertsPerToken: 2, ModelDim: 4, ExpertHiddenDim: 8, CapacityFactor: 1.25, NumShards: 2}
	plan, err := NewMoEParameterShardPlan(config)
	if err != nil {
		t.Fatal(err)
	}
	if err := plan.Validate(); err != nil {
		t.Fatal(err)
	}
	if plan.Shards[0].ExpertCount+plan.Shards[1].ExpertCount != config.NumExperts || plan.Shards[0].ParameterCount+plan.Shards[1].ParameterCount != config.ExpertParameterCount() {
		t.Fatalf("plan no cubre el modelo: %+v", plan.Shards)
	}
	large, err := NewMoEParameterShardPlan(New10TMoEConfig())
	if err != nil {
		t.Fatal(err)
	}
	if large.Shards[0].TotalBytes == 0 || large.Shards[0].OptimizerStateBytes <= large.Shards[0].WeightBytes {
		t.Fatalf("capacidad 10T inválida: %+v", large.Shards[0])
	}
}

func TestShardedMoEOptimizerStateRoundTrip(t *testing.T) {
	config := MoEConfig{NumExperts: 4, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 1.25, NumShards: 2}
	plan, err := NewMoEParameterShardPlan(config)
	if err != nil {
		t.Fatal(err)
	}
	shards := map[int]*ExpertShard{0: NewExpertShard(0, config, 801), 1: NewExpertShard(1, config, 802)}
	optimizers := map[int]*ExpertShardOptimizer{0: NewExpertShardOptimizer(shards[0]), 1: NewExpertShardOptimizer(shards[1])}
	for shard, optimizer := range optimizers {
		gradients := make(map[int]DenseExpertGradient)
		for expertID := range shards[shard].Experts {
			expert := shards[shard].Experts[expertID].(*DenseExpert)
			gradients[expertID] = DenseExpertGradient{WUp: make([]float64, len(expert.WUp)), WGate: make([]float64, len(expert.WGate)), WDown: make([]float64, len(expert.WDown))}
		}
		if err := optimizer.Apply(ExpertGradientBatch{Step: 1, Gradients: gradients}); err != nil {
			t.Fatal(err)
		}
	}
	directory := filepath.Join(t.TempDir(), "optimizer")
	if err := SaveShardedMoEOptimizerState(directory, optimizers, plan); err != nil {
		t.Fatal(err)
	}
	restored, err := LoadShardedMoEOptimizerState(directory, shards, plan)
	if err != nil {
		t.Fatal(err)
	}
	for shard, optimizer := range restored {
		if optimizer.Step != 1 || optimizer.Shard.ID != shard {
			t.Fatalf("optimizer restaurado incorrecto: shard=%d step=%d", shard, optimizer.Step)
		}
	}
}
