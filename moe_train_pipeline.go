package main

import (
	"context"
	"errors"
	"fmt"
)

// DistributedMoETrainer ejecuta steps globales sobre microbatches locales y
// coordina el AllReduce antes de aplicar cualquier optimizer.
type DistributedMoETrainer struct {
	Model     *TransformerLM
	Transport *RPCTransport
	Step      uint64
}

func NewDistributedMoETrainer(model *TransformerLM, transport *RPCTransport) (*DistributedMoETrainer, error) {
	if model == nil || model.Stack == nil {
		return nil, errors.New("modelo de pipeline nulo")
	}
	if transport == nil {
		return nil, errors.New("transporte de pipeline nulo")
	}
	return &DistributedMoETrainer{Model: model, Transport: transport}, nil
}

// Train ejecuta un elemento externo por step; cada elemento contiene los
// microbatches que se reducen antes del update. Devuelve la loss media por step.
func (t *DistributedMoETrainer) Train(ctx context.Context, steps [][][]int) ([]float64, error) {
	if t == nil || t.Model == nil || t.Transport == nil {
		return nil, errors.New("trainer distribuido incompleto")
	}
	if ctx == nil {
		return nil, errors.New("contexto de pipeline nulo")
	}
	losses := make([]float64, 0, len(steps))
	for _, microbatches := range steps {
		if err := ctx.Err(); err != nil {
			return losses, err
		}
		if len(microbatches) == 0 {
			return losses, errors.New("step sin microbatches")
		}
		t.Step++
		loss, err := t.trainStep(ctx, microbatches, t.Step)
		if err != nil {
			return losses, fmt.Errorf("step distribuido %d: %w", t.Step, err)
		}
		losses = append(losses, loss)
	}
	return losses, nil
}

func (t *DistributedMoETrainer) trainStep(ctx context.Context, microbatches [][]int, step uint64) (float64, error) {
	var totalLoss float64
	var expertInputs []map[int]ExpertGradientBatch
	var routerInputs []RouterGradientBatch
	var attentionInputs []AttentionGradientBatch
	var coreInputs []EmbeddingRMSNormGradientBatch
	for _, tokens := range microbatches {
		loss, experts, router, attention, core, err := t.Model.BuildMoEGradientBatchesWithCore(tokens, step)
		if err != nil {
			return 0, err
		}
		totalLoss += loss
		expertInputs = append(expertInputs, experts)
		routerInputs = append(routerInputs, router)
		attentionInputs = append(attentionInputs, attention)
		coreInputs = append(coreInputs, core)
	}
	experts, err := reduceExpertInputs(expertInputs)
	if err != nil {
		return 0, err
	}
	router, err := reduceRouterInputs(routerInputs)
	if err != nil {
		return 0, err
	}
	attention, err := reduceAttentionInputs(attentionInputs)
	if err != nil {
		return 0, err
	}
	core, err := reduceCoreInputs(coreInputs)
	if err != nil {
		return 0, err
	}
	if t.Transport.Collective != nil {
		bundle, err := t.Transport.Collective.AllReduce(ctx, CollectiveGradientBundle{Step: step, Experts: experts, Router: router, Attention: attention, Core: core})
		if err != nil {
			return 0, fmt.Errorf("allreduce: %w", err)
		}
		experts, router, attention, core = bundle.Experts, bundle.Router, bundle.Attention, bundle.Core
	}
	if err := t.Transport.ApplyGradients(ctx, experts); err != nil {
		return 0, err
	}
	if t.Model.MoERouterOptimizer == nil {
		t.Model.MoERouterOptimizer = NewMoERouterOptimizer()
	}
	if err := t.Model.MoERouterOptimizer.Apply(t.Model, router); err != nil {
		return 0, fmt.Errorf("router: %w", err)
	}
	if t.Model.MoEAttentionOptimizer == nil {
		t.Model.MoEAttentionOptimizer = NewMoEAttentionOptimizer()
	}
	if err := t.Model.MoEAttentionOptimizer.Apply(t.Model, attention); err != nil {
		return 0, fmt.Errorf("attention: %w", err)
	}
	if t.Model.MoECoreOptimizer == nil {
		t.Model.MoECoreOptimizer = NewMoECoreOptimizer()
	}
	if err := t.Model.MoECoreOptimizer.Apply(t.Model, core); err != nil {
		return 0, fmt.Errorf("embeddings/RMSNorm: %w", err)
	}
	return totalLoss / float64(len(microbatches)), nil
}

func reduceExpertInputs(inputs []map[int]ExpertGradientBatch) (map[int]ExpertGradientBatch, error) {
	if len(inputs) == 0 {
		return nil, errors.New("sin gradientes de expertos")
	}
	return ReduceExpertGradientBatches(inputs...)
}

func reduceRouterInputs(inputs []RouterGradientBatch) (RouterGradientBatch, error) {
	if len(inputs) == 0 {
		return RouterGradientBatch{}, errors.New("sin gradientes de router")
	}
	return ReduceRouterGradientBatches(inputs...)
}

func reduceAttentionInputs(inputs []AttentionGradientBatch) (AttentionGradientBatch, error) {
	if len(inputs) == 0 {
		return AttentionGradientBatch{}, errors.New("sin gradientes de attention")
	}
	return ReduceAttentionGradientBatches(inputs...)
}

func reduceCoreInputs(inputs []EmbeddingRMSNormGradientBatch) (EmbeddingRMSNormGradientBatch, error) {
	if len(inputs) == 0 {
		return EmbeddingRMSNormGradientBatch{}, errors.New("sin gradientes core")
	}
	return ReduceEmbeddingRMSNormGradientBatches(inputs...)
}
