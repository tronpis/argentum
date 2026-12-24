package main

import (
	"encoding/gob"
	"fmt"
	"os"
	"path/filepath"
)

const moeOptimizerStateVersion = 1

type DenseExpertMomentsState struct {
	FirstUp, SecondUp     []float64
	FirstGate, SecondGate []float64
	FirstDown, SecondDown []float64
}

type ExpertShardOptimizerState struct {
	Version      int
	ShardID      int
	Step         uint64
	LearningRate float64
	WeightDecay  float64
	ClipNorm     float64
	Beta1        float64
	Beta2        float64
	Epsilon      float64
	Moments      map[int]DenseExpertMomentsState
}

type DistributedMoEOptimizerState struct {
	Version int
	Shards  map[int]ExpertShardOptimizerState
}

func (o *ExpertShardOptimizer) Snapshot() (ExpertShardOptimizerState, error) {
	if o == nil || o.Shard == nil {
		return ExpertShardOptimizerState{}, fmt.Errorf("optimizer sin shard")
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	state := ExpertShardOptimizerState{Version: moeOptimizerStateVersion, ShardID: o.Shard.ID, Step: o.Step, LearningRate: o.LearningRate, WeightDecay: o.WeightDecay, ClipNorm: o.ClipNorm, Beta1: o.Beta1, Beta2: o.Beta2, Epsilon: o.Epsilon, Moments: make(map[int]DenseExpertMomentsState, len(o.Moments))}
	for expertID, moments := range o.Moments {
		state.Moments[expertID] = DenseExpertMomentsState{FirstUp: append([]float64(nil), moments.FirstUp...), SecondUp: append([]float64(nil), moments.SecondUp...), FirstGate: append([]float64(nil), moments.FirstGate...), SecondGate: append([]float64(nil), moments.SecondGate...), FirstDown: append([]float64(nil), moments.FirstDown...), SecondDown: append([]float64(nil), moments.SecondDown...)}
	}
	return state, nil
}

func RestoreExpertShardOptimizer(shard *ExpertShard, state ExpertShardOptimizerState) (*ExpertShardOptimizer, error) {
	if shard == nil {
		return nil, fmt.Errorf("shard nulo")
	}
	if state.Version != moeOptimizerStateVersion || state.ShardID != shard.ID {
		return nil, fmt.Errorf("estado de optimizer incompatible con shard %d", shard.ID)
	}
	optimizer := &ExpertShardOptimizer{Shard: shard, Step: state.Step, LearningRate: state.LearningRate, WeightDecay: state.WeightDecay, ClipNorm: state.ClipNorm, Beta1: state.Beta1, Beta2: state.Beta2, Epsilon: state.Epsilon, Moments: make(map[int]*denseExpertMoments, len(state.Moments))}
	for expertID, saved := range state.Moments {
		expert, ok := shard.Experts[expertID].(*DenseExpert)
		if !ok || expert == nil {
			return nil, fmt.Errorf("experto %d ausente en shard %d", expertID, shard.ID)
		}
		moments := &denseExpertMoments{FirstUp: append([]float64(nil), saved.FirstUp...), SecondUp: append([]float64(nil), saved.SecondUp...), FirstGate: append([]float64(nil), saved.FirstGate...), SecondGate: append([]float64(nil), saved.SecondGate...), FirstDown: append([]float64(nil), saved.FirstDown...), SecondDown: append([]float64(nil), saved.SecondDown...)}
		if len(moments.FirstUp) != len(expert.WUp) || len(moments.SecondUp) != len(expert.WUp) || len(moments.FirstGate) != len(expert.WGate) || len(moments.SecondGate) != len(expert.WGate) || len(moments.FirstDown) != len(expert.WDown) || len(moments.SecondDown) != len(expert.WDown) {
			return nil, fmt.Errorf("moments incompatibles para experto %d", expertID)
		}
		optimizer.Moments[expertID] = moments
	}
	return optimizer, nil
}

func SaveMoEOptimizerState(path string, optimizers map[int]*ExpertShardOptimizer) error {
	if path == "" {
		return fmt.Errorf("ruta de optimizer vacía")
	}
	state := DistributedMoEOptimizerState{Version: moeOptimizerStateVersion, Shards: make(map[int]ExpertShardOptimizerState, len(optimizers))}
	for shardID, optimizer := range optimizers {
		snapshot, err := optimizer.Snapshot()
		if err != nil {
			return err
		}
		if snapshot.ShardID != shardID {
			return fmt.Errorf("optimizer indexado como shard %d pero pertenece al shard %d", shardID, snapshot.ShardID)
		}
		state.Shards[shardID] = snapshot
	}
	return writeAtomicGob(path, state)
}

func LoadMoEOptimizerState(path string, shards map[int]*ExpertShard) (map[int]*ExpertShardOptimizer, error) {
	var state DistributedMoEOptimizerState
	if err := readGob(path, &state); err != nil {
		return nil, err
	}
	if state.Version != moeOptimizerStateVersion {
		return nil, fmt.Errorf("versión de optimizer no compatible: %d", state.Version)
	}
	optimizers := make(map[int]*ExpertShardOptimizer, len(state.Shards))
	for shardID, saved := range state.Shards {
		shard := shards[shardID]
		if shard == nil {
			return nil, fmt.Errorf("falta shard %d para restaurar optimizer", shardID)
		}
		optimizer, err := RestoreExpertShardOptimizer(shard, saved)
		if err != nil {
			return nil, err
		}
		optimizers[shardID] = optimizer
	}
	return optimizers, nil
}

func writeAtomicGob(path string, value any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".optimizer-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := gob.NewEncoder(tmp).Encode(value); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}
