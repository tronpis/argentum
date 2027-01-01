package main

import (
	"errors"
	"fmt"
	"math"
	"sync"
)

// EmbeddingRMSNormGradientBatch contiene los gradientes del embedding atado y
// de todas las RMSNorm entrenables del stack.
type EmbeddingRMSNormGradientBatch struct {
	Step       uint64
	Embeddings []float64
	Norms      map[string][]float64
}

// MoECoreOptimizer actualiza embeddings y RMSNorm en el coordinador con AdamW.
type MoECoreOptimizer struct {
	LearningRate float64
	WeightDecay  float64
	ClipNorm     float64
	Beta1        float64
	Beta2        float64
	Epsilon      float64
	Step         uint64
	first        map[string][]float64
	second       map[string][]float64
	mu           sync.Mutex
}

func NewMoECoreOptimizer() *MoECoreOptimizer {
	return &MoECoreOptimizer{LearningRate: 0.001, WeightDecay: 0.01, ClipNorm: 1, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8, first: make(map[string][]float64), second: make(map[string][]float64)}
}

// Apply actualiza Embeddings, RMSNorm de atención, RMSNorm FFN/MoE y Norm final.
func (o *MoECoreOptimizer) Apply(model *TransformerLM, batch EmbeddingRMSNormGradientBatch) error {
	if o == nil || model == nil || model.Stack == nil {
		return errors.New("optimizer o modelo core nulo")
	}
	if len(batch.Embeddings) == 0 || len(batch.Norms) == 0 {
		return errors.New("batch de embeddings/RMSNorm vacío")
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if batch.Step != 0 && batch.Step <= o.Step {
		return fmt.Errorf("step core fuera de orden: %d <= %d", batch.Step, o.Step)
	}
	if len(batch.Embeddings) != len(model.Embeddings) {
		return errors.New("tamaño de gradiente de embeddings incompatible")
	}
	globalNorm := 0.0
	for _, value := range batch.Embeddings {
		if err := finiteCoreValue(value); err != nil {
			return fmt.Errorf("embedding: %w", err)
		}
		globalNorm += value * value
	}
	for key, gradient := range batch.Norms {
		norm := coreNorm(model, key)
		if norm == nil || len(norm.Weight) != len(gradient) {
			return fmt.Errorf("RMSNorm %q incompatible", key)
		}
		for _, value := range gradient {
			if err := finiteCoreValue(value); err != nil {
				return fmt.Errorf("RMSNorm %q: %w", key, err)
			}
			globalNorm += value * value
		}
	}
	globalNorm = math.Sqrt(globalNorm)
	scale := 1.0
	if o.ClipNorm > 0 && globalNorm > o.ClipNorm {
		scale = o.ClipNorm / globalNorm
	}
	step := batch.Step
	if step == 0 {
		step = o.Step + 1
	}
	correction1 := 1 - math.Pow(o.Beta1, float64(step))
	correction2 := 1 - math.Pow(o.Beta2, float64(step))
	o.update("embeddings", model.Embeddings, batch.Embeddings, scale, step, correction1, correction2)
	for key, gradient := range batch.Norms {
		norm := coreNorm(model, key)
		o.update("norm:"+key, norm.Weight, gradient, scale, step, correction1, correction2)
	}
	o.Step = step
	return nil
}

func finiteCoreValue(value float64) error {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return errors.New("gradiente no finito")
	}
	return nil
}

func (o *MoECoreOptimizer) update(key string, parameters, gradients []float64, scale float64, step uint64, correction1, correction2 float64) {
	first := o.first[key]
	second := o.second[key]
	if len(first) != len(parameters) {
		first = make([]float64, len(parameters))
		second = make([]float64, len(parameters))
		o.first[key], o.second[key] = first, second
	}
	for i, gradient := range gradients {
		gradient *= scale
		first[i] = o.Beta1*first[i] + (1-o.Beta1)*gradient
		second[i] = o.Beta2*second[i] + (1-o.Beta2)*gradient*gradient
		parameters[i] *= 1 - o.LearningRate*o.WeightDecay
		parameters[i] -= o.LearningRate * (first[i] / correction1) / (math.Sqrt(second[i]/correction2) + o.Epsilon)
	}
}

func coreNorm(model *TransformerLM, key string) *RMSNorm {
	if key == "stack" {
		return &model.Stack.Norm
	}
	var layer int
	var kind string
	if _, err := fmt.Sscanf(key, "block:%d:%s", &layer, &kind); err != nil || layer < 0 || layer >= len(model.Stack.Blocks) || model.Stack.Blocks[layer] == nil {
		return nil
	}
	block := model.Stack.Blocks[layer]
	switch kind {
	case "attention":
		return &block.Attention.Norm
	case "ffn":
		return &block.FFNNorm
	case "moe":
		if block.MoE != nil {
			return &block.MoE.Norm
		}
	}
	return nil
}

func cloneCoreBatch(input EmbeddingRMSNormGradientBatch) EmbeddingRMSNormGradientBatch {
	result := EmbeddingRMSNormGradientBatch{Step: input.Step, Embeddings: append([]float64(nil), input.Embeddings...), Norms: make(map[string][]float64, len(input.Norms))}
	for key, values := range input.Norms {
		result.Norms[key] = append([]float64(nil), values...)
	}
	return result
}

// ReduceEmbeddingRMSNormGradientBatches suma réplicas sin compartir memoria.
func ReduceEmbeddingRMSNormGradientBatches(inputs ...EmbeddingRMSNormGradientBatch) (EmbeddingRMSNormGradientBatch, error) {
	if len(inputs) == 0 {
		return EmbeddingRMSNormGradientBatch{}, errors.New("sin batches core")
	}
	result := cloneCoreBatch(inputs[0])
	if result.Step == 0 || len(result.Embeddings) == 0 || len(result.Norms) == 0 {
		return EmbeddingRMSNormGradientBatch{}, errors.New("batch core inválido")
	}
	for _, input := range inputs[1:] {
		if input.Step != result.Step || len(input.Embeddings) != len(result.Embeddings) {
			return EmbeddingRMSNormGradientBatch{}, errors.New("batches core incompatibles")
		}
		for i, value := range input.Embeddings {
			result.Embeddings[i] += value
		}
		for key, values := range input.Norms {
			current, ok := result.Norms[key]
			if !ok || len(current) != len(values) {
				return EmbeddingRMSNormGradientBatch{}, fmt.Errorf("RMSNorm %q incompatible", key)
			}
			for i, value := range values {
				current[i] += value
			}
		}
	}
	return result, nil
}
