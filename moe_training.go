package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/rpc"
	"sync"
)

type DenseExpertGradient struct {
	WUp, WGate, WDown []float64
}

type ExpertGradientBatch struct {
	Step      uint64
	Gradients map[int]DenseExpertGradient
}

type denseExpertMoments struct {
	FirstUp, SecondUp     []float64
	FirstGate, SecondGate []float64
	FirstDown, SecondDown []float64
}

type ExpertShardOptimizer struct {
	Shard        *ExpertShard
	LearningRate float64
	WeightDecay  float64
	ClipNorm     float64
	Beta1        float64
	Beta2        float64
	Epsilon      float64
	Step         uint64
	Moments      map[int]*denseExpertMoments
	mu           sync.Mutex
}

func NewExpertShardOptimizer(shard *ExpertShard) *ExpertShardOptimizer {
	return &ExpertShardOptimizer{Shard: shard, LearningRate: 0.001, WeightDecay: 0.01, ClipNorm: 1, Beta1: 0.9, Beta2: 0.999, Epsilon: 1e-8, Moments: make(map[int]*denseExpertMoments)}
}

func (o *ExpertShardOptimizer) Apply(batch ExpertGradientBatch) error {
	if o == nil || o.Shard == nil {
		return errors.New("optimizer sin shard")
	}
	if len(batch.Gradients) == 0 {
		return errors.New("batch de gradientes vacío")
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if batch.Step != 0 && batch.Step <= o.Step {
		return fmt.Errorf("step de gradiente fuera de orden: %d <= %d", batch.Step, o.Step)
	}
	globalNorm := 0.0
	for expertID, gradient := range batch.Gradients {
		expert, ok := o.Shard.Experts[expertID].(*DenseExpert)
		if !ok || expert == nil {
			return fmt.Errorf("experto %d no es DenseExpert", expertID)
		}
		if err := validateGradient(expert, gradient); err != nil {
			return fmt.Errorf("gradiente del experto %d: %w", expertID, err)
		}
		for _, values := range [][]float64{gradient.WUp, gradient.WGate, gradient.WDown} {
			for _, value := range values {
				if math.IsNaN(value) || math.IsInf(value, 0) {
					return fmt.Errorf("gradiente no finito del experto %d", expertID)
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
	beta1Correction := 1 - math.Pow(o.Beta1, float64(step))
	beta2Correction := 1 - math.Pow(o.Beta2, float64(step))
	for expertID, gradient := range batch.Gradients {
		expert := o.Shard.Experts[expertID].(*DenseExpert)
		moments := o.momentsFor(expertID, expert)
		adamUpdate(expert.WUp, moments.FirstUp, moments.SecondUp, gradient.WUp, scale, o, beta1Correction, beta2Correction)
		adamUpdate(expert.WGate, moments.FirstGate, moments.SecondGate, gradient.WGate, scale, o, beta1Correction, beta2Correction)
		adamUpdate(expert.WDown, moments.FirstDown, moments.SecondDown, gradient.WDown, scale, o, beta1Correction, beta2Correction)
	}
	o.Step = step
	return nil
}

func validateGradient(expert *DenseExpert, gradient DenseExpertGradient) error {
	if len(gradient.WUp) != len(expert.WUp) || len(gradient.WGate) != len(expert.WGate) || len(gradient.WDown) != len(expert.WDown) {
		return errors.New("tamaños de gradiente incompatibles")
	}
	return nil
}

func (o *ExpertShardOptimizer) momentsFor(expertID int, expert *DenseExpert) *denseExpertMoments {
	if moments := o.Moments[expertID]; moments != nil {
		return moments
	}
	moments := &denseExpertMoments{FirstUp: make([]float64, len(expert.WUp)), SecondUp: make([]float64, len(expert.WUp)), FirstGate: make([]float64, len(expert.WGate)), SecondGate: make([]float64, len(expert.WGate)), FirstDown: make([]float64, len(expert.WDown)), SecondDown: make([]float64, len(expert.WDown))}
	o.Moments[expertID] = moments
	return moments
}

func adamUpdate(parameters, first, second, gradients []float64, scale float64, optimizer *ExpertShardOptimizer, correction1, correction2 float64) {
	for i, gradient := range gradients {
		gradient *= scale
		first[i] = optimizer.Beta1*first[i] + (1-optimizer.Beta1)*gradient
		second[i] = optimizer.Beta2*second[i] + (1-optimizer.Beta2)*gradient*gradient
		parameters[i] *= 1 - optimizer.LearningRate*optimizer.WeightDecay
		parameters[i] -= optimizer.LearningRate * (first[i] / correction1) / (math.Sqrt(second[i]/correction2) + optimizer.Epsilon)
	}
}

func (w *RPCExpertWorker) ApplyGradients(batch ExpertGradientBatch, applied *bool) error {
	if w == nil || w.Optimizer == nil {
		return errors.New("worker sin optimizer")
	}
	if err := w.Optimizer.Apply(batch); err != nil {
		return err
	}
	*applied = true
	return nil
}

func (t *RPCTransport) ApplyGradients(ctx context.Context, batches map[int]ExpertGradientBatch) error {
	if ctx == nil {
		return errors.New("contexto RPC nulo")
	}
	var wg sync.WaitGroup
	var mu sync.Mutex
	var first error
	for shard, batch := range batches {
		client := t.Clients[shard]
		if client == nil {
			return fmt.Errorf("RPC client para shard %d no disponible", shard)
		}
		wg.Add(1)
		go func(shard int, client *rpc.Client, batch ExpertGradientBatch) {
			defer wg.Done()
			var applied bool
			err := t.callWithRetry(ctx, client, "RPCExpertWorker.ApplyGradients", batch, &applied)
			if err == nil && !applied {
				err = errors.New("worker no confirmó aplicación de gradientes")
			}
			if err != nil {
				mu.Lock()
				if first == nil {
					first = fmt.Errorf("aplicar gradientes en shard %d: %w", shard, err)
				}
				mu.Unlock()
			}
		}(shard, client, batch)
	}
	wg.Wait()
	return first
}
