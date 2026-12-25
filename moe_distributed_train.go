package main

import (
	"context"
	"errors"
)

// TrainDistributedMoEStep ejecuta un paso de entrenamiento de expertos:
// backward local, extracción de gradientes, health check y aplicación AdamW
// remota por shard. El router, atención y embeddings permanecen en el
// coordinador y requieren una reducción colectiva separada.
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
	loss, batches, err := model.BuildMoEGradientBatches(tokens, step)
	if err != nil {
		return 0, err
	}
	if err := transport.ApplyGradients(ctx, batches); err != nil {
		return 0, err
	}
	return loss, nil
}
