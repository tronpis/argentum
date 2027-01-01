package main

import (
	"fmt"
	"math"
)

// BuildMoEGradientBatches ejecuta el backward completo de una ventana y
// extrae los gradientes de los expertos que participaron en el top-k. Los
// gradientes quedan agrupados por shard y son compatibles con ApplyGradients.
func (m *TransformerLM) BuildMoEGradientBatches(tokens []int, step uint64) (float64, map[int]ExpertGradientBatch, error) {
	loss, batches, _, _, _, err := m.buildMoEGradientBatches(tokens, step)
	return loss, batches, err
}

// BuildMoEGradientBatchesWithRouter extraecha también los gradientes de los
// routers del coordinador, además de los gradientes de expertos por shard.
func (m *TransformerLM) BuildMoEGradientBatchesWithRouter(tokens []int, step uint64) (float64, map[int]ExpertGradientBatch, RouterGradientBatch, error) {
	loss, batches, router, _, _, err := m.buildMoEGradientBatches(tokens, step)
	return loss, batches, router, err
}

// BuildMoEGradientBatchesWithAttention extrae expertos, router y attention.
func (m *TransformerLM) BuildMoEGradientBatchesWithAttention(tokens []int, step uint64) (float64, map[int]ExpertGradientBatch, RouterGradientBatch, AttentionGradientBatch, error) {
	loss, batches, router, attention, _, err := m.buildMoEGradientBatches(tokens, step)
	return loss, batches, router, attention, err
}

// BuildMoEGradientBatchesWithCore extrae expertos, router, attention,
// embeddings y RMSNorm desde una única pasada de backward.
func (m *TransformerLM) BuildMoEGradientBatchesWithCore(tokens []int, step uint64) (float64, map[int]ExpertGradientBatch, RouterGradientBatch, AttentionGradientBatch, EmbeddingRMSNormGradientBatch, error) {
	return m.buildMoEGradientBatches(tokens, step)
}

func (m *TransformerLM) buildMoEGradientBatches(tokens []int, step uint64) (float64, map[int]ExpertGradientBatch, RouterGradientBatch, AttentionGradientBatch, EmbeddingRMSNormGradientBatch, error) {
	if m == nil || m.Stack == nil {
		return 0, nil, RouterGradientBatch{}, AttentionGradientBatch{}, EmbeddingRMSNormGradientBatch{}, fmt.Errorf("modelo Transformer nulo")
	}
	if len(tokens) < 2 {
		return 0, nil, RouterGradientBatch{}, AttentionGradientBatch{}, EmbeddingRMSNormGradientBatch{}, fmt.Errorf("se requieren al menos dos tokens")
	}
	graph, loss := m.fullLoss(tokens)
	graph.backward(loss)
	batches := make(map[int]ExpertGradientBatch)
	routerBatch := RouterGradientBatch{Step: step, Layers: make(map[int]RouterGradient)}
	attentionBatch := AttentionGradientBatch{Step: step, Layers: make(map[int]AttentionGradient)}
	coreBatch := EmbeddingRMSNormGradientBatch{Step: step, Embeddings: extractGradients(graph, m.Embeddings), Norms: make(map[string][]float64)}
	for layer, block := range m.Stack.Blocks {
		if block == nil {
			continue
		}
		if block.Attention != nil {
			attentionBatch.Layers[layer] = AttentionGradient{
				WQ: extractGradients(graph, block.Attention.WQ), WK: extractGradients(graph, block.Attention.WK),
				WV: extractGradients(graph, block.Attention.WV), WO: extractGradients(graph, block.Attention.WO),
			}
			coreBatch.Norms[fmt.Sprintf("block:%d:attention", layer)] = extractGradients(graph, block.Attention.Norm.Weight)
		}
		if block.MoE == nil {
			coreBatch.Norms[fmt.Sprintf("block:%d:ffn", layer)] = extractGradients(graph, block.FFNNorm.Weight)
			continue
		}
		coreBatch.Norms[fmt.Sprintf("block:%d:moe", layer)] = extractGradients(graph, block.MoE.Norm.Weight)
		routerBatch.Layers[layer] = RouterGradient{
			Weights: extractGradients(graph, block.MoE.Router.Weights),
			Bias:    extractGradients(graph, block.MoE.Router.Bias),
		}
		config := block.MoE.Config
		for expertID, expert := range block.MoE.Experts {
			gradient := DenseExpertGradient{WUp: extractGradients(graph, expert.WUp), WGate: extractGradients(graph, expert.WGate), WDown: extractGradients(graph, expert.WDown)}
			if !hasNonZeroGradient(gradient) {
				continue
			}
			shard := config.ShardForExpert(expertID)
			batch := batches[shard]
			if batch.Gradients == nil {
				batch.Step = step
				batch.Gradients = make(map[int]DenseExpertGradient)
			}
			batch.Gradients[expertID] = gradient
			batches[shard] = batch
		}
	}
	coreBatch.Norms["stack"] = extractGradients(graph, m.Stack.Norm.Weight)
	return loss.value, batches, routerBatch, attentionBatch, coreBatch, nil
}

func extractGradients(graph *adGraph, parameters []float64) []float64 {
	gradients := make([]float64, len(parameters))
	for i := range parameters {
		if node := graph.params[&parameters[i]]; node != nil {
			gradients[i] = node.grad
		}
	}
	return gradients
}

func hasNonZeroGradient(gradient DenseExpertGradient) bool {
	for _, values := range [][]float64{gradient.WUp, gradient.WGate, gradient.WDown} {
		for _, value := range values {
			if value != 0 && !math.IsNaN(value) && !math.IsInf(value, 0) {
				return true
			}
		}
	}
	return false
}

// ReduceExpertGradientBatches suma microbatches o réplicas que comparten
// expertos. Mantiene el step y copia los slices para evitar aliasing.
func ReduceExpertGradientBatches(inputs ...map[int]ExpertGradientBatch) (map[int]ExpertGradientBatch, error) {
	result := make(map[int]ExpertGradientBatch)
	for _, input := range inputs {
		for shard, batch := range input {
			if batch.Step == 0 || len(batch.Gradients) == 0 {
				return nil, fmt.Errorf("batch inválido para shard %d", shard)
			}
			current, exists := result[shard]
			if !exists {
				current = ExpertGradientBatch{Step: batch.Step, Gradients: make(map[int]DenseExpertGradient)}
			} else if current.Step != batch.Step {
				return nil, fmt.Errorf("steps incompatibles en shard %d: %d y %d", shard, current.Step, batch.Step)
			}
			for expertID, gradient := range batch.Gradients {
				if existing, ok := current.Gradients[expertID]; ok {
					if err := addDenseExpertGradients(&existing, gradient); err != nil {
						return nil, fmt.Errorf("experto %d shard %d: %w", expertID, shard, err)
					}
					current.Gradients[expertID] = existing
				} else {
					current.Gradients[expertID] = cloneDenseExpertGradient(gradient)
				}
			}
			result[shard] = current
		}
	}
	return result, nil
}

func cloneDenseExpertGradient(input DenseExpertGradient) DenseExpertGradient {
	return DenseExpertGradient{WUp: append([]float64(nil), input.WUp...), WGate: append([]float64(nil), input.WGate...), WDown: append([]float64(nil), input.WDown...)}
}

func addDenseExpertGradients(destination *DenseExpertGradient, source DenseExpertGradient) error {
	if len(destination.WUp) != len(source.WUp) || len(destination.WGate) != len(source.WGate) || len(destination.WDown) != len(source.WDown) {
		return fmt.Errorf("tamaños incompatibles")
	}
	for i := range destination.WUp {
		destination.WUp[i] += source.WUp[i]
	}
	for i := range destination.WGate {
		destination.WGate[i] += source.WGate[i]
	}
	for i := range destination.WDown {
		destination.WDown[i] += source.WDown[i]
	}
	return nil
}
