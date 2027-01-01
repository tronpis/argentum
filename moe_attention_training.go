package main

import (
	"errors"
	"fmt"
	"math"
	"sync"
)

// AttentionGradient contiene los gradientes de las cuatro proyecciones de una capa.
type AttentionGradient struct {
	WQ, WK, WV, WO []float64
}

// AttentionGradientBatch agrupa gradientes de attention por capa Transformer.
type AttentionGradientBatch struct {
	Step   uint64
	Layers map[int]AttentionGradient
}

// MoEAttentionOptimizer mantiene estado AdamW para attention en el coordinador.
type MoEAttentionOptimizer struct {
	LearningRate float64
	WeightDecay  float64
	ClipNorm     float64
	Beta1        float64
	Beta2        float64
	Epsilon      float64
	Step         uint64
	moments      map[int]*attentionMoments
	mu           sync.Mutex
}

type attentionMoments struct {
	FirstQ, SecondQ []float64
	FirstK, SecondK []float64
	FirstV, SecondV []float64
	FirstO, SecondO []float64
}

func NewMoEAttentionOptimizer() *MoEAttentionOptimizer {
	return &MoEAttentionOptimizer{LearningRate: 0.001, WeightDecay: 0.01, ClipNorm: 1, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8, moments: make(map[int]*attentionMoments)}
}

// Apply actualiza WQ/WK/WV/WO de las capas attention con AdamW.
func (o *MoEAttentionOptimizer) Apply(model *TransformerLM, batch AttentionGradientBatch) error {
	if o == nil || model == nil || model.Stack == nil {
		return errors.New("optimizer o modelo de attention nulo")
	}
	if len(batch.Layers) == 0 {
		return errors.New("batch de attention vacío")
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if batch.Step != 0 && batch.Step <= o.Step {
		return fmt.Errorf("step de attention fuera de orden: %d <= %d", batch.Step, o.Step)
	}
	globalNorm := 0.0
	for layer, gradient := range batch.Layers {
		a := attentionLayer(model, layer)
		if a == nil {
			return fmt.Errorf("capa attention %d no disponible", layer)
		}
		if err := validateAttentionGradient(a, gradient); err != nil {
			return fmt.Errorf("gradiente de attention %d: %w", layer, err)
		}
		for _, values := range [][]float64{gradient.WQ, gradient.WK, gradient.WV, gradient.WO} {
			for _, value := range values {
				if math.IsNaN(value) || math.IsInf(value, 0) {
					return fmt.Errorf("gradiente no finito en attention %d", layer)
				}
				globalNorm += value * value
			}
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
	for layer, gradient := range batch.Layers {
		a := attentionLayer(model, layer)
		moments := o.momentsFor(layer, a)
		adamAttentionUpdate(a.WQ, moments.FirstQ, moments.SecondQ, gradient.WQ, scale, o, correction1, correction2)
		adamAttentionUpdate(a.WK, moments.FirstK, moments.SecondK, gradient.WK, scale, o, correction1, correction2)
		adamAttentionUpdate(a.WV, moments.FirstV, moments.SecondV, gradient.WV, scale, o, correction1, correction2)
		adamAttentionUpdate(a.WO, moments.FirstO, moments.SecondO, gradient.WO, scale, o, correction1, correction2)
	}
	o.Step = step
	return nil
}

func attentionLayer(model *TransformerLM, layer int) *MaskedSelfAttention {
	if layer < 0 || layer >= len(model.Stack.Blocks) || model.Stack.Blocks[layer] == nil {
		return nil
	}
	return model.Stack.Blocks[layer].Attention
}

func validateAttentionGradient(a *MaskedSelfAttention, gradient AttentionGradient) error {
	if len(gradient.WQ) != len(a.WQ) || len(gradient.WK) != len(a.WK) || len(gradient.WV) != len(a.WV) || len(gradient.WO) != len(a.WO) {
		return errors.New("tamaños incompatibles")
	}
	return nil
}

func (o *MoEAttentionOptimizer) momentsFor(layer int, a *MaskedSelfAttention) *attentionMoments {
	if moments := o.moments[layer]; moments != nil {
		return moments
	}
	moments := &attentionMoments{FirstQ: make([]float64, len(a.WQ)), SecondQ: make([]float64, len(a.WQ)), FirstK: make([]float64, len(a.WK)), SecondK: make([]float64, len(a.WK)), FirstV: make([]float64, len(a.WV)), SecondV: make([]float64, len(a.WV)), FirstO: make([]float64, len(a.WO)), SecondO: make([]float64, len(a.WO))}
	o.moments[layer] = moments
	return moments
}

func adamAttentionUpdate(parameters, first, second, gradients []float64, scale float64, optimizer *MoEAttentionOptimizer, correction1, correction2 float64) {
	for i, gradient := range gradients {
		gradient *= scale
		first[i] = optimizer.Beta1*first[i] + (1-optimizer.Beta1)*gradient
		second[i] = optimizer.Beta2*second[i] + (1-optimizer.Beta2)*gradient*gradient
		parameters[i] *= 1 - optimizer.LearningRate*optimizer.WeightDecay
		parameters[i] -= optimizer.LearningRate * (first[i] / correction1) / (math.Sqrt(second[i]/correction2) + optimizer.Epsilon)
	}
}

func cloneAttentionGradient(input AttentionGradient) AttentionGradient {
	return AttentionGradient{WQ: append([]float64(nil), input.WQ...), WK: append([]float64(nil), input.WK...), WV: append([]float64(nil), input.WV...), WO: append([]float64(nil), input.WO...)}
}

// ReduceAttentionGradientBatches suma batches de réplicas sin compartir memoria.
func ReduceAttentionGradientBatches(inputs ...AttentionGradientBatch) (AttentionGradientBatch, error) {
	result := AttentionGradientBatch{Layers: make(map[int]AttentionGradient)}
	for _, input := range inputs {
		if input.Step == 0 || len(input.Layers) == 0 {
			return AttentionGradientBatch{}, errors.New("batch de attention inválido")
		}
		if result.Step == 0 {
			result.Step = input.Step
		} else if result.Step != input.Step {
			return AttentionGradientBatch{}, fmt.Errorf("steps de attention incompatibles: %d y %d", result.Step, input.Step)
		}
		for layer, gradient := range input.Layers {
			current, ok := result.Layers[layer]
			if !ok {
				result.Layers[layer] = cloneAttentionGradient(gradient)
				continue
			}
			if err := addAttentionGradients(&current, gradient); err != nil {
				return AttentionGradientBatch{}, fmt.Errorf("capa attention %d: %w", layer, err)
			}
			result.Layers[layer] = current
		}
	}
	return result, nil
}

func addAttentionGradients(destination *AttentionGradient, source AttentionGradient) error {
	if len(destination.WQ) != len(source.WQ) || len(destination.WK) != len(source.WK) || len(destination.WV) != len(source.WV) || len(destination.WO) != len(source.WO) {
		return errors.New("tamaños incompatibles")
	}
	for i := range destination.WQ {
		destination.WQ[i] += source.WQ[i]
	}
	for i := range destination.WK {
		destination.WK[i] += source.WK[i]
	}
	for i := range destination.WV {
		destination.WV[i] += source.WV[i]
	}
	for i := range destination.WO {
		destination.WO[i] += source.WO[i]
	}
	return nil
}
