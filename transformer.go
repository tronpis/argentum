package main

import (
	"fmt"
	"math"
)

// TransformerStack apila bloques causales y mantiene un KV cache independiente
// por capa. La salida final usa RMSNorm, como en arquitecturas Transformer modernas.
type TransformerStack struct {
	Blocks []*TransformerBlock
	Norm   RMSNorm
	Dim    int
}

type TransformerCache struct {
	Layers []*KVCache
}

// normalizeAttentionConfig convierte los valores opcionales a defaults seguros
// y rechaza geometrías que no pueden representarse correctamente con GQA.
func normalizeAttentionConfig(config AttentionConfig) (AttentionConfig, error) {
	if config.Dim < 1 {
		return config, fmt.Errorf("dim debe ser >= 1")
	}
	if config.Heads < 1 {
		return config, fmt.Errorf("heads debe ser >= 1")
	}
	if config.Dim%config.Heads != 0 {
		return config, fmt.Errorf("dim (%d) debe ser divisible por heads (%d)", config.Dim, config.Heads)
	}
	if config.KVHeads == 0 {
		config.KVHeads = config.Heads
	}
	if config.KVHeads < 1 || config.KVHeads > config.Heads {
		return config, fmt.Errorf("kv-heads debe estar entre 1 y heads")
	}
	if config.Heads%config.KVHeads != 0 {
		return config, fmt.Errorf("heads (%d) debe ser divisible por kv-heads (%d)", config.Heads, config.KVHeads)
	}
	if config.RoPE.Base <= 1 || math.IsNaN(config.RoPE.Base) || math.IsInf(config.RoPE.Base, 0) {
		config.RoPE = NewRotaryEmbedding(10000)
	}
	return config, nil
}

func NewTransformerStack(layers int, config AttentionConfig, intermediate int, seed int64) (*TransformerStack, error) {
	if layers < 1 {
		return nil, fmt.Errorf("layers debe ser >= 1")
	}
	var err error
	config, err = normalizeAttentionConfig(config)
	if err != nil {
		return nil, err
	}
	stack := &TransformerStack{Dim: config.Dim, Norm: NewRMSNorm(config.Dim, 1e-6), Blocks: make([]*TransformerBlock, layers)}
	for i := range stack.Blocks {
		stack.Blocks[i] = NewTransformerBlock(config, intermediate, seed+int64(i)*1009)
	}
	return stack, nil
}

// NewTransformerStackWithMoE es la variante opt-in; el constructor existente
// conserva exactamente la arquitectura densa y su formato de checkpoint.
func NewTransformerStackWithMoE(layers int, config AttentionConfig, intermediate int, moeConfig MoEConfig, seed int64) (*TransformerStack, error) {
	if layers < 1 {
		return nil, fmt.Errorf("layers debe ser >= 1")
	}
	var err error
	config, err = normalizeAttentionConfig(config)
	if err != nil {
		return nil, err
	}
	stack := &TransformerStack{Dim: config.Dim, Norm: NewRMSNorm(config.Dim, 1e-6), Blocks: make([]*TransformerBlock, layers)}
	for i := range stack.Blocks {
		stack.Blocks[i], err = NewTransformerBlockWithMoE(config, intermediate, moeConfig, seed+int64(i)*1009)
		if err != nil {
			return nil, err
		}
	}
	return stack, nil
}

func (s *TransformerStack) NewCache() *TransformerCache {
	cache := &TransformerCache{Layers: make([]*KVCache, len(s.Blocks))}
	for i, block := range s.Blocks {
		cache.Layers[i] = block.Attention.NewCache()
	}
	return cache
}

func (s *TransformerStack) Forward(sequence [][]float64) [][]float64 {
	states := sequence
	for _, block := range s.Blocks {
		states = block.Forward(states)
	}
	for i := range states {
		states[i] = s.Norm.Apply(states[i])
	}
	return states
}

func (s *TransformerStack) Append(cache *TransformerCache, input []float64, position int) []float64 {
	state := input
	for i, block := range s.Blocks {
		state = block.Append(cache.Layers[i], state, position)
	}
	return s.Norm.Apply(state)
}
