package main

import (
	"fmt"
	"os"
	"path/filepath"
)

const shardedOptimizerManifestVersion = 1

// MoEParameterShard describe el ownership físico de expertos y su memoria.
type MoEParameterShard struct {
	ShardID             int    `json:"shard_id"`
	FirstExpert         int    `json:"first_expert"`
	ExpertCount         int    `json:"expert_count"`
	ParameterCount      uint64 `json:"parameter_count"`
	WeightBytes         uint64 `json:"weight_bytes"`
	OptimizerStateBytes uint64 `json:"optimizer_state_bytes"`
	TotalBytes          uint64 `json:"total_bytes"`
}

// MoEParameterShardPlan es el mapa completo de ownership del modelo experto.
type MoEParameterShardPlan struct {
	Config MoEConfig
	Shards []MoEParameterShard
}

func NewMoEParameterShardPlan(config MoEConfig) (MoEParameterShardPlan, error) {
	if err := config.Validate(); err != nil {
		return MoEParameterShardPlan{}, err
	}
	plan := MoEParameterShardPlan{Config: config, Shards: make([]MoEParameterShard, config.NumShards)}
	for shard := range plan.Shards {
		first := config.NumExperts
		last := -1
		for expert := 0; expert < config.NumExperts; expert++ {
			if config.ShardForExpert(expert) == shard {
				if first == config.NumExperts {
					first = expert
				}
				last = expert
			}
		}
		count := 0
		if last >= first {
			count = last - first + 1
		}
		parameters := uint64(count) * config.ParametersPerExpert()
		weights := parameters * uint64(8)
		optimizer := parameters * uint64(16) // first + second moment, float64.
		plan.Shards[shard] = MoEParameterShard{ShardID: shard, FirstExpert: first, ExpertCount: count, ParameterCount: parameters, WeightBytes: weights, OptimizerStateBytes: optimizer, TotalBytes: weights + optimizer}
	}
	if err := plan.Validate(); err != nil {
		return MoEParameterShardPlan{}, err
	}
	return plan, nil
}

func (p MoEParameterShardPlan) Validate() error {
	if err := p.Config.Validate(); err != nil {
		return err
	}
	if len(p.Shards) != p.Config.NumShards {
		return fmt.Errorf("plan tiene %d shards; se esperaban %d", len(p.Shards), p.Config.NumShards)
	}
	var experts, parameters uint64
	for shard, entry := range p.Shards {
		if entry.ShardID != shard || entry.ExpertCount != p.Config.ExpertsInShard(shard) {
			return fmt.Errorf("ownership inválido para shard %d", shard)
		}
		want := uint64(entry.ExpertCount) * p.Config.ParametersPerExpert()
		if entry.ParameterCount != want || entry.WeightBytes != want*8 || entry.OptimizerStateBytes != want*16 || entry.TotalBytes != want*24 {
			return fmt.Errorf("capacidad inválida para shard %d", shard)
		}
		experts += uint64(entry.ExpertCount)
		parameters += entry.ParameterCount
	}
	if experts != uint64(p.Config.NumExperts) || parameters != p.Config.ExpertParameterCount() {
		return fmt.Errorf("el plan no cubre exactamente los expertos y parámetros")
	}
	return nil
}

func (p MoEParameterShardPlan) Shard(shard int) (MoEParameterShard, error) {
	if err := p.Validate(); err != nil {
		return MoEParameterShard{}, err
	}
	if shard < 0 || shard >= len(p.Shards) {
		return MoEParameterShard{}, fmt.Errorf("shard fuera de rango: %d", shard)
	}
	return p.Shards[shard], nil
}

type shardedOptimizerManifest struct {
	Version    int                 `json:"version"`
	ModelDim   int                 `json:"model_dim"`
	NumExperts int                 `json:"num_experts"`
	NumShards  int                 `json:"num_shards"`
	Files      []string            `json:"files"`
	SHA256     map[string]string   `json:"sha256"`
	Shards     []MoEParameterShard `json:"shards"`
}

// SaveShardedMoEOptimizerState guarda un archivo independiente por shard.
func SaveShardedMoEOptimizerState(directory string, optimizers map[int]*ExpertShardOptimizer, plan MoEParameterShardPlan) error {
	if err := plan.Validate(); err != nil {
		return err
	}
	if directory == "" {
		return fmt.Errorf("directorio de optimizer vacío")
	}
	parent := filepath.Dir(directory)
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(parent, ".moe-optimizer-*")
	if err != nil {
		return err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(tmp)
		}
	}()
	files := make([]string, 0, plan.Config.NumShards)
	checksums := make(map[string]string)
	for shard := 0; shard < plan.Config.NumShards; shard++ {
		optimizer := optimizers[shard]
		if optimizer == nil || optimizer.Shard == nil || optimizer.Shard.ID != shard {
			return fmt.Errorf("optimizer ausente o incorrecto para shard %d", shard)
		}
		state, err := optimizer.Snapshot()
		if err != nil {
			return err
		}
		name := fmt.Sprintf("optimizer-shard-%04d.gob", shard)
		if err := writeGob(filepath.Join(tmp, name), state); err != nil {
			return err
		}
		digest, err := fileSHA256(filepath.Join(tmp, name))
		if err != nil {
			return err
		}
		files = append(files, name)
		checksums[name] = digest
	}
	manifest := shardedOptimizerManifest{Version: shardedOptimizerManifestVersion, ModelDim: plan.Config.ModelDim, NumExperts: plan.Config.NumExperts, NumShards: plan.Config.NumShards, Files: files, SHA256: checksums, Shards: plan.Shards}
	if err := writeJSON(filepath.Join(tmp, "manifest.json"), manifest); err != nil {
		return err
	}
	if err := replaceDirectory(tmp, directory); err != nil {
		return err
	}
	cleanup = false
	return nil
}

// LoadShardedMoEOptimizerState restaura cada estado solo en su shard owner.
func LoadShardedMoEOptimizerState(directory string, shards map[int]*ExpertShard, plan MoEParameterShardPlan) (map[int]*ExpertShardOptimizer, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	var manifest shardedOptimizerManifest
	if err := readJSON(filepath.Join(directory, "manifest.json"), &manifest); err != nil {
		return nil, err
	}
	if manifest.Version != shardedOptimizerManifestVersion || manifest.NumShards != plan.Config.NumShards || manifest.NumExperts != plan.Config.NumExperts || len(manifest.Files) != plan.Config.NumShards {
		return nil, fmt.Errorf("manifest de optimizer incompatible")
	}
	for _, name := range manifest.Files {
		want := manifest.SHA256[name]
		got, err := fileSHA256(filepath.Join(directory, name))
		if err != nil {
			return nil, err
		}
		if want == "" || got != want {
			return nil, fmt.Errorf("checksum inválido para %s", name)
		}
	}
	result := make(map[int]*ExpertShardOptimizer, plan.Config.NumShards)
	for shard := 0; shard < plan.Config.NumShards; shard++ {
		worker := shards[shard]
		if worker == nil {
			return nil, fmt.Errorf("falta shard %d", shard)
		}
		var state ExpertShardOptimizerState
		if err := readGob(filepath.Join(directory, fmt.Sprintf("optimizer-shard-%04d.gob", shard)), &state); err != nil {
			return nil, err
		}
		optimizer, err := RestoreExpertShardOptimizer(worker, state)
		if err != nil {
			return nil, err
		}
		result[shard] = optimizer
	}
	return result, nil
}
