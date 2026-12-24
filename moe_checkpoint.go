package main

import (
	"crypto/sha256"
	"encoding/gob"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

const distributedMoECheckpointVersion = 1

type DistributedMoEManifest struct {
	Version         int               `json:"version"`
	ModelDim        int               `json:"model_dim"`
	NumExperts      int               `json:"num_experts"`
	NumShards       int               `json:"num_shards"`
	ExpertsPerToken int               `json:"experts_per_token"`
	ExpertHiddenDim int               `json:"expert_hidden_dim"`
	Files           []string          `json:"files"`
	SHA256          map[string]string `json:"sha256"`
}

type distributedMoEModelFile struct {
	Version int
	Model   *TransformerLM
}

type distributedMoEShardFile struct {
	Version int
	ShardID int
	Config  MoEConfig
	Experts map[int]map[int]*SwiGLU
}

// SaveDistributedMoECheckpoint escribe un checkpoint particionado. El modelo
// base conserva atención, embeddings, normas y router, mientras cada shard.gob
// contiene solamente los expertos asignados a ese shard.
func SaveDistributedMoECheckpoint(directory string, model *TransformerLM) error {
	if directory == "" {
		return fmt.Errorf("directorio de checkpoint vacío")
	}
	if err := model.Validate(); err != nil {
		return fmt.Errorf("modelo MoE inválido: %w", err)
	}
	config, ok := modelMoEConfig(model)
	if !ok {
		return fmt.Errorf("el modelo no contiene bloques MoE")
	}
	if config.NumShards < 1 {
		return fmt.Errorf("cantidad de shards inválida")
	}

	parent := filepath.Dir(directory)
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(parent, ".moe-checkpoint-*")
	if err != nil {
		return err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(tmp)
		}
	}()

	base := cloneModelWithoutMoEExperts(model)
	if err := writeGob(filepath.Join(tmp, "model.gob"), distributedMoEModelFile{Version: distributedMoECheckpointVersion, Model: base}); err != nil {
		return err
	}
	files := []string{"model.gob"}
	for shard := 0; shard < config.NumShards; shard++ {
		shardFile := distributedMoEShardFile{Version: distributedMoECheckpointVersion, ShardID: shard, Config: config, Experts: make(map[int]map[int]*SwiGLU)}
		for layer, block := range model.Stack.Blocks {
			if block.MoE == nil {
				continue
			}
			for expertID, expert := range block.MoE.Experts {
				if config.ShardForExpert(expertID) == shard {
					if shardFile.Experts[layer] == nil {
						shardFile.Experts[layer] = make(map[int]*SwiGLU)
					}
					shardFile.Experts[layer][expertID] = expert
				}
			}
		}
		name := fmt.Sprintf("shard-%04d.gob", shard)
		if err := writeGob(filepath.Join(tmp, name), shardFile); err != nil {
			return err
		}
		files = append(files, name)
	}

	manifest := DistributedMoEManifest{
		Version: distributedMoECheckpointVersion, ModelDim: config.ModelDim,
		NumExperts: config.NumExperts, NumShards: config.NumShards,
		ExpertsPerToken: config.ExpertsPerToken, ExpertHiddenDim: config.ExpertHiddenDim,
		Files: files, SHA256: make(map[string]string, len(files)),
	}
	for _, name := range files {
		digest, err := fileSHA256(filepath.Join(tmp, name))
		if err != nil {
			return err
		}
		manifest.SHA256[name] = digest
	}
	if err := writeJSON(filepath.Join(tmp, "manifest.json"), manifest); err != nil {
		return err
	}
	if err := replaceDirectory(tmp, directory); err != nil {
		return err
	}
	cleanup = false
	return nil
}

// LoadDistributedMoECheckpoint verifica hashes y reconstruye los expertos en
// memoria. Si falta un shard o se corrompe un archivo, no devuelve un modelo.
func LoadDistributedMoECheckpoint(directory string) (*TransformerLM, DistributedMoEManifest, error) {
	var manifest DistributedMoEManifest
	if err := readJSON(filepath.Join(directory, "manifest.json"), &manifest); err != nil {
		return nil, manifest, err
	}
	if manifest.Version != distributedMoECheckpointVersion || manifest.NumShards < 1 || len(manifest.Files) == 0 {
		return nil, manifest, fmt.Errorf("manifest MoE inválido o incompatible")
	}
	for _, name := range manifest.Files {
		want := manifest.SHA256[name]
		if want == "" {
			return nil, manifest, fmt.Errorf("falta checksum para %s", name)
		}
		got, err := fileSHA256(filepath.Join(directory, name))
		if err != nil {
			return nil, manifest, err
		}
		if got != want {
			return nil, manifest, fmt.Errorf("checksum inválido para %s", name)
		}
	}
	var base distributedMoEModelFile
	if err := readGob(filepath.Join(directory, "model.gob"), &base); err != nil {
		return nil, manifest, err
	}
	if base.Version != distributedMoECheckpointVersion || base.Model == nil {
		return nil, manifest, fmt.Errorf("modelo base MoE inválido")
	}
	model := base.Model
	config, ok := modelMoEConfig(model)
	if !ok || config.NumShards != manifest.NumShards || config.NumExperts != manifest.NumExperts {
		return nil, manifest, fmt.Errorf("manifest y modelo MoE no coinciden")
	}
	for _, block := range model.Stack.Blocks {
		if block != nil && block.MoE != nil {
			block.MoE.Experts = make([]*SwiGLU, config.NumExperts)
		}
	}
	for shard := 0; shard < manifest.NumShards; shard++ {
		var saved distributedMoEShardFile
		name := fmt.Sprintf("shard-%04d.gob", shard)
		if err := readGob(filepath.Join(directory, name), &saved); err != nil {
			return nil, manifest, err
		}
		if saved.Version != distributedMoECheckpointVersion || saved.ShardID != shard {
			return nil, manifest, fmt.Errorf("shard %d inválido", shard)
		}
		for layer, experts := range saved.Experts {
			if layer < 0 || layer >= len(model.Stack.Blocks) || model.Stack.Blocks[layer].MoE == nil {
				return nil, manifest, fmt.Errorf("shard %d contiene una capa inválida", shard)
			}
			for expertID, expert := range experts {
				if expertID < 0 || expertID >= config.NumExperts || config.ShardForExpert(expertID) != shard || expert == nil {
					return nil, manifest, fmt.Errorf("experto %d está en shard incorrecto", expertID)
				}
				model.Stack.Blocks[layer].MoE.Experts[expertID] = expert
			}
		}
	}
	if err := model.Validate(); err != nil {
		return nil, manifest, fmt.Errorf("modelo reconstruido inválido: %w", err)
	}
	return model, manifest, nil
}

func modelMoEConfig(model *TransformerLM) (MoEConfig, bool) {
	if model == nil || model.Stack == nil {
		return MoEConfig{}, false
	}
	var config MoEConfig
	found := false
	for _, block := range model.Stack.Blocks {
		if block != nil && block.MoE != nil {
			if !found {
				config, found = block.MoE.Config, true
			} else if block.MoE.Config != config {
				return MoEConfig{}, false
			}
		}
	}
	return config, found
}

func cloneModelWithoutMoEExperts(model *TransformerLM) *TransformerLM {
	clone := *model
	clone.Stack = &TransformerStack{Dim: model.Stack.Dim, Norm: model.Stack.Norm, Blocks: make([]*TransformerBlock, len(model.Stack.Blocks))}
	for i, original := range model.Stack.Blocks {
		block := *original
		if original.MoE != nil {
			moe := *original.MoE
			moe.Experts = nil
			block.MoE = &moe
		}
		clone.Stack.Blocks[i] = &block
	}
	return &clone
}

func writeGob(path string, value any) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := gob.NewEncoder(file).Encode(value); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

func readGob(path string, value any) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	return gob.NewDecoder(file).Decode(value)
}

func writeJSON(path string, value any) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(value); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

func readJSON(path string, value any) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	return json.NewDecoder(file).Decode(value)
}

func fileSHA256(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func replaceDirectory(source, destination string) error {
	backup := destination + ".previous"
	_ = os.RemoveAll(backup)
	if err := os.Rename(destination, backup); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("preparar reemplazo de checkpoint: %w", err)
	}
	if err := os.Rename(source, destination); err != nil {
		_ = os.Rename(backup, destination)
		return fmt.Errorf("instalar checkpoint: %w", err)
	}
	return os.RemoveAll(backup)
}
