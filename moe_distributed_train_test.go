package main

import (
	"context"
	"net"
	"testing"
)

func TestTrainDistributedMoEStep(t *testing.T) {
	config := testLocalMoEConfig()
	model, err := NewTransformerLMWithMoE(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, config, 501)
	if err != nil {
		t.Fatal(err)
	}
	workerShard := NewExpertShard(0, config, 502)
	workerExpert := workerShard.Experts[0].(*DenseExpert)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	go func() { _ = ServeExpertShard(listener, workerShard) }()
	transport, err := DialRPCShards(map[int]string{0: listener.Addr().String()})
	if err != nil {
		t.Fatal(err)
	}
	defer transport.Close()
	collective, err := NewCollectiveServer(1)
	if err != nil {
		t.Fatal(err)
	}
	collectiveListener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer collectiveListener.Close()
	collectiveCtx, cancelCollective := context.WithCancel(context.Background())
	defer cancelCollective()
	go func() { _ = ServeCollectiveContext(collectiveCtx, collectiveListener, collective) }()
	transport.Collective, err = DialCollective(collectiveListener.Addr().String(), 0)
	if err != nil {
		t.Fatal(err)
	}
	beforeExpert := workerExpert.WUp[0]
	beforeRouter := model.Stack.Blocks[0].MoE.Router.Weights[0]
	beforeAttention := model.Stack.Blocks[0].Attention.WQ[0]
	beforeEmbedding := model.Embeddings[0]
	beforeAttentionNorm := model.Stack.Blocks[0].Attention.Norm.Weight[0]
	beforeMoENorm := model.Stack.Blocks[0].MoE.Norm.Weight[0]
	beforeStackNorm := model.Stack.Norm.Weight[0]
	loss, err := TrainDistributedMoEStep(context.Background(), model, model.Tokenizer.Encode("abc"), 1, transport)
	if err != nil {
		t.Fatal(err)
	}
	if loss <= 0 || workerExpert.WUp[0] == beforeExpert {
		t.Fatalf("paso distribuido no aplicó update al experto: loss=%v before=%v after=%v", loss, beforeExpert, workerExpert.WUp[0])
	}
	if model.Stack.Blocks[0].MoE.Router.Weights[0] == beforeRouter {
		t.Fatalf("paso distribuido no aplicó update al router: before=%v after=%v", beforeRouter, model.Stack.Blocks[0].MoE.Router.Weights[0])
	}
	if model.Stack.Blocks[0].Attention.WQ[0] == beforeAttention {
		t.Fatalf("paso distribuido no aplicó update a attention: before=%v after=%v", beforeAttention, model.Stack.Blocks[0].Attention.WQ[0])
	}
	if model.Embeddings[0] == beforeEmbedding {
		t.Fatalf("paso distribuido no aplicó update a embeddings")
	}
	if model.Stack.Blocks[0].Attention.Norm.Weight[0] == beforeAttentionNorm || model.Stack.Blocks[0].MoE.Norm.Weight[0] == beforeMoENorm || model.Stack.Norm.Weight[0] == beforeStackNorm {
		t.Fatalf("paso distribuido no aplicó update a todas las RMSNorm")
	}
}
