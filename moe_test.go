package main

import (
	"context"
	"net"
	"testing"
)

func TestMoERuntimeRoutingAndLocalShards(t *testing.T) {
	config := MoEConfig{NumExperts: 4, ExpertsPerToken: 2, ModelDim: 4, ExpertHiddenDim: 8, CapacityFactor: 1.5, NumShards: 2}
	runtime, err := NewLocalMoERuntime(config, 61)
	if err != nil {
		t.Fatal(err)
	}
	tokens := [][]float64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}
	output, balance, err := runtime.Forward(context.Background(), tokens)
	if err != nil {
		t.Fatal(err)
	}
	if len(output) != len(tokens) || len(output[0]) != config.ModelDim {
		t.Fatalf("salida MoE inesperada: %dx%d", len(output), len(output[0]))
	}
	if balance < 0 {
		t.Fatalf("balance inválido: %f", balance)
	}
	assignments, _ := runtime.Router.Route(tokens)
	for _, assignment := range assignments {
		if assignment.Expert < 0 || assignment.Expert >= config.NumExperts || assignment.Weight <= 0 {
			t.Fatalf("routing inválido: %+v", assignment)
		}
	}
}

func Test10TMoEConfigIsSymbolic(t *testing.T) {
	config := New10TMoEConfig()
	if config.TotalParameters != 10_000_000_000_000 || config.NumExperts == 0 {
		t.Fatalf("configuración 10T inválida: %+v", config)
	}
	if config.ExpertParameterCount() != 9_999_992_487_936 {
		t.Fatalf("conteo físico de expertos inesperado: %d", config.ExpertParameterCount())
	}
	if err := config.Validate(); err != nil {
		t.Fatal(err)
	}
	var total uint64
	for shard := 0; shard < config.NumShards; shard++ {
		total += config.ParametersForShard(shard)
	}
	if total != config.ExpertParameterCount() {
		t.Fatalf("los shards no cubren exactamente los expertos: %d != %d", total, config.ExpertParameterCount())
	}
}

func TestRemoteMoERuntimeDoesNotMaterializeCoordinatorExperts(t *testing.T) {
	config := MoEConfig{NumExperts: 4, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 1.25, NumShards: 2}
	runtime, err := NewRemoteMoERuntime(config, 73, &LocalTransport{Shards: map[int]*ExpertShard{}})
	if err != nil {
		t.Fatal(err)
	}
	if runtime.Router == nil || runtime.Transport == nil {
		t.Fatal("runtime remoto incompleto")
	}
	if local, ok := runtime.Transport.(*LocalTransport); ok && len(local.Shards) != 0 {
		t.Fatal("el coordinador remoto no debe materializar shards")
	}
	worker := NewExpertShard(1, config, 74)
	if len(worker.Experts) != config.ExpertsInShard(1) {
		t.Fatalf("worker materializó %d expertos; se esperaban %d", len(worker.Experts), config.ExpertsInShard(1))
	}
}

func TestMoEForwardRejectsWrongTokenDimension(t *testing.T) {
	config := MoEConfig{NumExperts: 2, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 1.25, NumShards: 1}
	runtime, err := NewRemoteMoERuntime(config, 75, &LocalTransport{Shards: map[int]*ExpertShard{}})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := runtime.Forward(context.Background(), [][]float64{{1}}); err == nil {
		t.Fatal("se aceptó un token con dimensión incorrecta")
	}
}

func TestMoEForwardHonorsCanceledContext(t *testing.T) {
	config := MoEConfig{NumExperts: 2, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 1.25, NumShards: 1}
	runtime, err := NewLocalMoERuntime(config, 76)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err := runtime.Forward(ctx, [][]float64{{1, 0}}); err == nil {
		t.Fatal("se procesó un forward con contexto cancelado")
	}
}

func TestMoERPCTransport(t *testing.T) {
	config := MoEConfig{NumExperts: 2, ExpertsPerToken: 1, ModelDim: 2, ExpertHiddenDim: 4, CapacityFactor: 2, NumShards: 1}
	shard := NewExpertShard(0, config, 71)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	go func() { _ = ServeExpertShard(listener, shard) }()
	transport, err := DialRPCShards(map[int]string{0: listener.Addr().String()})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		for _, client := range transport.Clients {
			_ = client.Close()
		}
	}()
	runtime, err := NewLocalMoERuntime(config, 72)
	if err != nil {
		t.Fatal(err)
	}
	runtime.Transport = transport
	if _, _, err := runtime.Forward(context.Background(), [][]float64{{1, 0}, {0, 1}}); err != nil {
		t.Fatal(err)
	}
}
