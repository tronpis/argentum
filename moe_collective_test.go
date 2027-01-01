package main

import (
	"context"
	"net"
	"testing"
	"time"
)

func TestRPCCollectiveAllReduce(t *testing.T) {
	collective, err := NewCollectiveServer(2)
	if err != nil {
		t.Fatal(err)
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	defer listener.Close()
	go func() { _ = ServeCollectiveContext(ctx, listener, collective) }()
	clients := make([]*RPCCollectiveClient, 2)
	for rank := range clients {
		clients[rank], err = DialCollective(listener.Addr().String(), rank)
		if err != nil {
			t.Fatal(err)
		}
		defer clients[rank].Close()
	}
	makeBundle := func(value float64) CollectiveGradientBundle {
		return CollectiveGradientBundle{
			Step:      1,
			Router:    RouterGradientBatch{Step: 1, Layers: map[int]RouterGradient{0: {Weights: []float64{value}, Bias: []float64{value}}}},
			Attention: AttentionGradientBatch{Step: 1, Layers: map[int]AttentionGradient{0: {WQ: []float64{value}, WK: []float64{value}, WV: []float64{value}, WO: []float64{value}}}},
			Core:      EmbeddingRMSNormGradientBatch{Step: 1, Embeddings: []float64{value}, Norms: map[string][]float64{"stack": {value}}},
		}
	}
	responses := make(chan CollectiveGradientBundle, 2)
	errs := make(chan error, 2)
	for rank := range clients {
		go func(rank int) {
			result, err := clients[rank].AllReduce(ctx, makeBundle(float64(rank+1)))
			if err != nil {
				errs <- err
				return
			}
			responses <- result
		}(rank)
	}
	for range clients {
		select {
		case err := <-errs:
			t.Fatal(err)
		case result := <-responses:
			if result.Router.Layers[0].Weights[0] != 3 || result.Attention.Layers[0].WQ[0] != 3 || result.Core.Embeddings[0] != 3 {
				t.Fatalf("allreduce incorrecto: %+v", result)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("allreduce no completó la barrera")
		}
	}
}
