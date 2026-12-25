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
	before := workerExpert.WUp[0]
	loss, err := TrainDistributedMoEStep(context.Background(), model, model.Tokenizer.Encode("abc"), 1, transport)
	if err != nil {
		t.Fatal(err)
	}
	if loss <= 0 || workerExpert.WUp[0] == before {
		t.Fatalf("paso distribuido no aplicó update: loss=%v before=%v after=%v", loss, before, workerExpert.WUp[0])
	}
}
