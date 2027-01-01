package main

import (
	"context"
	"net"
	"testing"
)

func TestDistributedMoETrainerPipeline(t *testing.T) {
	config := testLocalMoEConfig()
	model, err := NewTransformerLMWithMoE(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, config, 901)
	if err != nil {
		t.Fatal(err)
	}
	workerListener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer workerListener.Close()
	go func() { _ = ServeExpertShard(workerListener, NewExpertShard(0, config, 902)) }()
	transport, err := DialRPCShards(map[int]string{0: workerListener.Addr().String()})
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
	collectiveCtx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _ = ServeCollectiveContext(collectiveCtx, collectiveListener, collective) }()
	transport.Collective, err = DialCollective(collectiveListener.Addr().String(), 0)
	if err != nil {
		t.Fatal(err)
	}
	trainer, err := NewDistributedMoETrainer(model, transport)
	if err != nil {
		t.Fatal(err)
	}
	losses, err := trainer.Train(context.Background(), [][][]int{
		{model.Tokenizer.Encode("abc"), model.Tokenizer.Encode("bcd")},
		{model.Tokenizer.Encode("cde"), model.Tokenizer.Encode("def")},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(losses) != 2 || losses[0] <= 0 || losses[1] <= 0 || trainer.Step != 2 {
		t.Fatalf("pipeline incompleto: losses=%v step=%d", losses, trainer.Step)
	}
	if model.MoERouterOptimizer.Step != 2 || model.MoEAttentionOptimizer.Step != 2 || model.MoECoreOptimizer.Step != 2 {
		t.Fatalf("optimizers no avanzaron juntos: router=%d attention=%d core=%d", model.MoERouterOptimizer.Step, model.MoEAttentionOptimizer.Step, model.MoECoreOptimizer.Step)
	}
}
