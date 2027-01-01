package main

import (
	"context"
	"errors"
	"fmt"
)

// TrainDistributedMoEStep ejecuta un paso de entrenamiento de expertos:
// backward local, extracción de gradientes, health check y aplicación AdamW
// remota por shard. Router, attention, embeddings y RMSNorm se actualizan en
// el coordinador.
func TrainDistributedMoEStep(ctx context.Context, model *TransformerLM, tokens []int, step uint64, transport *RPCTransport) (float64, error) {
	if ctx == nil {
		return 0, errors.New("contexto de entrenamiento nulo")
	}
	if model == nil {
		return 0, errors.New("modelo de entrenamiento nulo")
	}
	if transport == nil {
		return 0, errors.New("transporte de entrenamiento nulo")
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if err := transport.Health(ctx); err != nil {
		return 0, err
	}
	loss, batches, routerBatch, attentionBatch, coreBatch, err := model.BuildMoEGradientBatchesWithCore(tokens, step)
	if err != nil {
		return 0, err
	}
	if transport.Collective != nil {
		bundle, err := transport.Collective.AllReduce(ctx, CollectiveGradientBundle{Step: step, Experts: batches, Router: routerBatch, Attention: attentionBatch, Core: coreBatch})
		if err != nil {
			return 0, fmt.Errorf("allreduce colectivo del step %d: %w", step, err)
		}
		batches, routerBatch, attentionBatch, coreBatch = bundle.Experts, bundle.Router, bundle.Attention, bundle.Core
	}
	if err := transport.ApplyGradients(ctx, batches); err != nil {
		return 0, err
	}
	if len(routerBatch.Layers) > 0 {
		if model.MoERouterOptimizer == nil {
			model.MoERouterOptimizer = NewMoERouterOptimizer()
		}
		if err := model.MoERouterOptimizer.Apply(model, routerBatch); err != nil {
			return 0, fmt.Errorf("actualizar router coordinador: %w", err)
		}
	}
	if len(attentionBatch.Layers) > 0 {
		if model.MoEAttentionOptimizer == nil {
			model.MoEAttentionOptimizer = NewMoEAttentionOptimizer()
		}
		if err := model.MoEAttentionOptimizer.Apply(model, attentionBatch); err != nil {
			return 0, fmt.Errorf("actualizar attention coordinadora: %w", err)
		}
	}
	if model.MoECoreOptimizer == nil {
		model.MoECoreOptimizer = NewMoECoreOptimizer()
	}
	if err := model.MoECoreOptimizer.Apply(model, coreBatch); err != nil {
		return 0, fmt.Errorf("actualizar embeddings y RMSNorm: %w", err)
	}
	return loss, nil
}
