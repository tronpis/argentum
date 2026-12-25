package main

import (
	"errors"
	"fmt"
	"math"
	"sync"
)

// RouterGradient contiene los gradientes de una capa MoE para sus logits.
type RouterGradient struct {
	Weights []float64
	Bias    []float64
}

// RouterGradientBatch agrupa gradientes de router por capa Transformer.
type RouterGradientBatch struct {
	Step   uint64
	Layers map[int]RouterGradient
}

// MoERouterOptimizer mantiene estado AdamW para los routers del coordinador.
type MoERouterOptimizer struct {
	LearningRate float64
	WeightDecay  float64
	ClipNorm     float64
	Beta1        float64
	Beta2        float64
	Epsilon      float64
	Step         uint64
	moments      map[int]*routerMoments
	mu           sync.Mutex
}

type routerMoments struct {
	FirstWeights, SecondWeights []float64
	FirstBias, SecondBias       []float64
}

func NewMoERouterOptimizer() *MoERouterOptimizer {
	return &MoERouterOptimizer{LearningRate: 0.001, WeightDecay: 0.01, ClipNorm: 1, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8, moments: make(map[int]*routerMoments)}
}

// Apply actualiza los routers locales del modelo con AdamW y clipping global.
func (o *MoERouterOptimizer) Apply(model *TransformerLM, batch RouterGradientBatch) error {
	if o == nil || model == nil || model.Stack == nil {
		return errors.New("optimizer o modelo de router nulo")
	}
	if len(batch.Layers) == 0 {
		return errors.New("batch de router vacío")
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if batch.Step != 0 && batch.Step <= o.Step {
		return fmt.Errorf("step de router fuera de orden: %d <= %d", batch.Step, o.Step)
	}
	globalNorm := 0.0
	for layer, gradient := range batch.Layers {
		block := routerBlock(model, layer)
		if block == nil || block.MoE == nil {
			return fmt.Errorf("capa MoE %d no disponible", layer)
		}
		if len(gradient.Weights) != len(block.MoE.Router.Weights) || len(gradient.Bias) != len(block.MoE.Router.Bias) {
			return fmt.Errorf("tamaños de gradiente incompatibles en router %d", layer)
		}
		for _, values := range [][]float64{gradient.Weights, gradient.Bias} {
			for _, value := range values {
				if math.IsNaN(value) || math.IsInf(value, 0) {
					return fmt.Errorf("gradiente no finito en router %d", layer)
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
		block := routerBlock(model, layer)
		moments := o.momentsFor(layer, block.MoE.Router)
		adamRouterUpdate(block.MoE.Router.Weights, moments.FirstWeights, moments.SecondWeights, gradient.Weights, scale, o, correction1, correction2)
		adamRouterUpdate(block.MoE.Router.Bias, moments.FirstBias, moments.SecondBias, gradient.Bias, scale, o, correction1, correction2)
	}
	o.Step = step
	return nil
}

func routerBlock(model *TransformerLM, layer int) *TransformerBlock {
	if layer < 0 || layer >= len(model.Stack.Blocks) {
		return nil
	}
	return model.Stack.Blocks[layer]
}

func (o *MoERouterOptimizer) momentsFor(layer int, router *Router) *routerMoments {
	if moments := o.moments[layer]; moments != nil {
		return moments
	}
	moments := &routerMoments{FirstWeights: make([]float64, len(router.Weights)), SecondWeights: make([]float64, len(router.Weights)), FirstBias: make([]float64, len(router.Bias)), SecondBias: make([]float64, len(router.Bias))}
	o.moments[layer] = moments
	return moments
}

func adamRouterUpdate(parameters, first, second, gradients []float64, scale float64, optimizer *MoERouterOptimizer, correction1, correction2 float64) {
	for i, gradient := range gradients {
		gradient *= scale
		first[i] = optimizer.Beta1*first[i] + (1-optimizer.Beta1)*gradient
		second[i] = optimizer.Beta2*second[i] + (1-optimizer.Beta2)*gradient*gradient
		parameters[i] *= 1 - optimizer.LearningRate*optimizer.WeightDecay
		parameters[i] -= optimizer.LearningRate * (first[i] / correction1) / (math.Sqrt(second[i]/correction2) + optimizer.Epsilon)
	}
}

func cloneRouterGradient(input RouterGradient) RouterGradient {
	return RouterGradient{Weights: append([]float64(nil), input.Weights...), Bias: append([]float64(nil), input.Bias...)}
}

// ReduceRouterGradientBatches suma gradientes de réplicas sin aliasar slices.
func ReduceRouterGradientBatches(inputs ...RouterGradientBatch) (RouterGradientBatch, error) {
	result := RouterGradientBatch{Layers: make(map[int]RouterGradient)}
	for _, input := range inputs {
		if input.Step == 0 || len(input.Layers) == 0 {
			return RouterGradientBatch{}, errors.New("batch de router inválido")
		}
		if result.Step == 0 {
			result.Step = input.Step
		} else if result.Step != input.Step {
			return RouterGradientBatch{}, fmt.Errorf("steps de router incompatibles: %d y %d", result.Step, input.Step)
		}
		for layer, gradient := range input.Layers {
			current, ok := result.Layers[layer]
			if !ok {
				result.Layers[layer] = cloneRouterGradient(gradient)
				continue
			}
			if len(current.Weights) != len(gradient.Weights) || len(current.Bias) != len(gradient.Bias) {
				return RouterGradientBatch{}, fmt.Errorf("tamaños incompatibles en router %d", layer)
			}
			for i := range current.Weights {
				current.Weights[i] += gradient.Weights[i]
			}
			for i := range current.Bias {
				current.Bias[i] += gradient.Bias[i]
			}
			result.Layers[layer] = current
		}
	}
	return result, nil
}
