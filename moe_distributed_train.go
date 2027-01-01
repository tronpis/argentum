package main

import (
	"context"
	"errors"
	"fmt"
)

// TrainDistributedMoEStep ejecuta un paso de entrenamiento de expertos:
// backward local, extracción de gradientes, health check y aplicación AdamW
// remota por shard. Router y attention se actualizan en el coordinador.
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
	loss, batches, routerBatch, attentionBatch, err := model.BuildMoEGradientBatchesWithAttention(tokens, step)
	if err != nil {
		return 0, err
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
	return loss, nil
}
