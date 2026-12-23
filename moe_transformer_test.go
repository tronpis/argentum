package main

import (
	"math"
	"testing"
)

func testLocalMoEConfig() MoEConfig {
	return MoEConfig{NumExperts: 2, ExpertsPerToken: 1, ModelDim: 4, ExpertHiddenDim: 8, CapacityFactor: 1, NumShards: 1}
}

func TestMoETransformerBlockForwardTopK(t *testing.T) {
	block, err := NewMoETransformerBlock(testLocalMoEConfig(), 101)
	if err != nil {
		t.Fatal(err)
	}
	sequence := [][]float64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}
	outputs, balance, dropped := block.ForwardWithLoss(sequence)
	if len(outputs) != len(sequence) || len(outputs[0]) != 4 {
		t.Fatalf("salida MoE inesperada: %dx%d", len(outputs), len(outputs[0]))
	}
	if math.IsNaN(balance) || math.IsInf(balance, 0) || dropped != 0 {
		t.Fatalf("pérdidas MoE inválidas: balance=%v dropped=%v", balance, dropped)
	}
}

func TestTransformerLMWithMoEIntegrationAndCache(t *testing.T) {
	config := AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}
	lm, err := NewTransformerLMWithMoE(config, 1, 8, testLocalMoEConfig(), 103)
	if err != nil {
		t.Fatal(err)
	}
	tokens := lm.Tokenizer.Encode("abc")
	full := lm.Forward(tokens)
	cache := lm.Stack.NewCache()
	incremental := make([][]float64, len(tokens))
	for i, token := range tokens {
		incremental[i] = lm.Stack.Append(cache, lm.embedding(token, i), i)
	}
	for position := range full {
		for d := range full[position] {
			if diff := full[position][d] - incremental[position][d]; math.Abs(diff) > 1e-9 {
				t.Fatalf("forward/cache MoE difieren en %d/%d: %g", position, d, diff)
			}
		}
	}
}

func TestMoERouterGradientNumerical(t *testing.T) {
	config := AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}
	lm, err := NewTransformerLMWithMoE(config, 1, 8, testLocalMoEConfig(), 107)
	if err != nil {
		t.Fatal(err)
	}
	tokens := lm.Tokenizer.Encode("abc")
	graph, loss := lm.fullLoss(tokens)
	graph.backward(loss)
	parameter := &lm.Stack.Blocks[0].MoE.Router.Weights[0]
	node, ok := graph.params[parameter]
	if !ok {
		t.Fatal("el router no fue registrado en adGraph")
	}
	analytic := node.grad
	original := *parameter
	epsilon := 1e-5
	*parameter = original + epsilon
	plusGraph, plusLoss := lm.fullLoss(tokens)
	_ = plusGraph
	*parameter = original - epsilon
	minusGraph, minusLoss := lm.fullLoss(tokens)
	_ = minusGraph
	*parameter = original
	numeric := (plusLoss.value - minusLoss.value) / (2 * epsilon)
	if math.Abs(analytic-numeric) > 2e-3 {
		t.Fatalf("gradiente router incorrecto: analítico=%v numérico=%v", analytic, numeric)
	}
}
