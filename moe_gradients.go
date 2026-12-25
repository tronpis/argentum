package main

import (
	"fmt"
	"math"
)

// BuildMoEGradientBatches ejecuta el backward completo de una ventana y
// extrae los gradientes de los expertos que participaron en el top-k. Los
// gradientes quedan agrupados por shard y son compatibles con ApplyGradients.
func (m *TransformerLM) BuildMoEGradientBatches(tokens []int, step uint64) (float64, map[int]ExpertGradientBatch, error) {
	if m == nil || m.Stack == nil {
		return 0, nil, fmt.Errorf("modelo Transformer nulo")
	}
	if len(tokens) < 2 {
		return 0, nil, fmt.Errorf("se requieren al menos dos tokens")
	}
	graph, loss := m.fullLoss(tokens)
	graph.backward(loss)
	batches := make(map[int]ExpertGradientBatch)
	for _, block := range m.Stack.Blocks {
		if block == nil || block.MoE == nil {
			continue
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
	return loss.value, batches, nil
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
