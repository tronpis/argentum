package main

import (
	"context"
	"net"
	"testing"
)

func benchmarkMoEModel(b *testing.B) (*TransformerLM, MoEConfig, []int) {
	b.Helper()
	config := testLocalMoEConfig()
	model, err := NewTransformerLMWithMoE(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 1, 8, config, 1201)
	if err != nil {
		b.Fatal(err)
	}
	return model, config, model.Tokenizer.Encode("abcdef")
}

func BenchmarkMoEBackwardGradientExtraction(b *testing.B) {
	model, _, tokens := benchmarkMoEModel(b)
	b.ReportAllocs()
	b.ResetTimer()
	for step := 1; step <= b.N; step++ {
		if _, _, _, _, _, err := model.BuildMoEGradientBatchesWithCore(tokens, uint64(step)); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkRPCExpertRoundTrip(b *testing.B) {
	_, config, _ := benchmarkMoEModel(b)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		b.Fatal(err)
	}
	defer listener.Close()
	go func() { _ = ServeExpertShard(listener, NewExpertShard(0, config, 1202)) }()
	transport, err := DialRPCShards(map[int]string{0: listener.Addr().String()})
	if err != nil {
		b.Fatal(err)
	}
	defer transport.Close()
	batch := ExpertBatch{Items: []ExpertItem{{Token: 0, Expert: 0, Vector: []float64{1, 0, 0, 0}}}}
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := transport.Exchange(ctx, map[int]ExpertBatch{0: batch}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkCollectiveAllReduceRoundTrip(b *testing.B) {
	collective, err := NewCollectiveServer(1)
	if err != nil {
		b.Fatal(err)
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		b.Fatal(err)
	}
	defer listener.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _ = ServeCollectiveContext(ctx, listener, collective) }()
	client, err := DialCollective(listener.Addr().String(), 0)
	if err != nil {
		b.Fatal(err)
	}
	defer client.Close()
	bundle := CollectiveGradientBundle{Step: 1, Router: RouterGradientBatch{Step: 1, Layers: map[int]RouterGradient{0: {Weights: []float64{1}, Bias: []float64{1}}}}, Attention: AttentionGradientBatch{Step: 1, Layers: map[int]AttentionGradient{0: {WQ: []float64{1}, WK: []float64{1}, WV: []float64{1}, WO: []float64{1}}}}, Core: EmbeddingRMSNormGradientBatch{Step: 1, Embeddings: []float64{1}, Norms: map[string][]float64{"stack": {1}}}}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		bundle.Step = uint64(i + 1)
		if _, err := client.AllReduce(ctx, bundle); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDistributedMoEPipelineStep(b *testing.B) {
	model, config, tokens := benchmarkMoEModel(b)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		b.Fatal(err)
	}
	defer listener.Close()
	go func() { _ = ServeExpertShard(listener, NewExpertShard(0, config, 1203)) }()
	transport, err := DialRPCShards(map[int]string{0: listener.Addr().String()})
	if err != nil {
		b.Fatal(err)
	}
	defer transport.Close()
	trainer, err := NewDistributedMoETrainer(model, transport)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := trainer.Train(context.Background(), [][][]int{{tokens}}); err != nil {
			b.Fatal(err)
		}
	}
}
