package main

import "fmt"

// TransformerStack apila bloques causales y mantiene un KV cache independiente
// por capa. La salida final usa RMSNorm, como en arquitecturas modernas.
type TransformerStack struct {
	Blocks []*TransformerBlock
	Norm   RMSNorm
	Dim    int
}

type TransformerCache struct {
	Layers []*KVCache
}

func NewTransformerStack(layers int, config AttentionConfig, intermediate int, seed int64) (*TransformerStack, error) {
	if layers < 1 {
		return nil, fmt.Errorf("layers debe ser >= 1")
	}
	if config.Dim < 1 {
		return nil, fmt.Errorf("dim debe ser >= 1")
	}
	stack := &TransformerStack{Dim: config.Dim, Norm: NewRMSNorm(config.Dim, 1e-6), Blocks: make([]*TransformerBlock, layers)}
	for i := range stack.Blocks {
		stack.Blocks[i] = NewTransformerBlock(config, intermediate, seed+int64(i)*1009)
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
