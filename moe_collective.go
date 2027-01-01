package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/rpc"
	"sync"
)

// CollectiveGradientBundle contiene todos los gradientes que deben compartir
// los coordinadores en una misma ronda de entrenamiento.
type CollectiveGradientBundle struct {
	Step      uint64
	Experts   map[int]ExpertGradientBatch
	Router    RouterGradientBatch
	Attention AttentionGradientBatch
	Core      EmbeddingRMSNormGradientBatch
}

type CollectiveSubmitRequest struct {
	Rank   int
	Bundle CollectiveGradientBundle
}

type CollectiveSubmitResponse struct {
	Bundle CollectiveGradientBundle
}

type collectiveRound struct {
	submissions map[int]CollectiveGradientBundle
	result      CollectiveGradientBundle
	ready       chan struct{}
	served      int
}

// CollectiveServer implementa una barrera AllReduce por step. Todos los
// coordinadores deben enviar exactamente una contribución por ronda.
type CollectiveServer struct {
	WorldSize int
	mu        sync.Mutex
	rounds    map[uint64]*collectiveRound
}

func NewCollectiveServer(worldSize int) (*CollectiveServer, error) {
	if worldSize < 1 {
		return nil, errors.New("world size colectivo debe ser positivo")
	}
	return &CollectiveServer{WorldSize: worldSize, rounds: make(map[uint64]*collectiveRound)}, nil
}

func (s *CollectiveServer) Submit(request CollectiveSubmitRequest, response *CollectiveSubmitResponse) error {
	if s == nil || s.WorldSize < 1 {
		return errors.New("servidor colectivo inválido")
	}
	if request.Rank < 0 || request.Rank >= s.WorldSize {
		return fmt.Errorf("rank colectivo inválido: %d", request.Rank)
	}
	if request.Bundle.Step == 0 {
		return errors.New("step colectivo inválido")
	}
	s.mu.Lock()
	round := s.rounds[request.Bundle.Step]
	if round == nil {
		round = &collectiveRound{submissions: make(map[int]CollectiveGradientBundle), ready: make(chan struct{})}
		s.rounds[request.Bundle.Step] = round
	}
	if _, exists := round.submissions[request.Rank]; exists {
		s.mu.Unlock()
		return fmt.Errorf("rank %d duplicado en step %d", request.Rank, request.Bundle.Step)
	}
	round.submissions[request.Rank] = request.Bundle
	if len(round.submissions) == s.WorldSize {
		result, err := reduceCollectiveBundles(round.submissions)
		if err != nil {
			delete(s.rounds, request.Bundle.Step)
			close(round.ready)
			s.mu.Unlock()
			return err
		}
		round.result = result
		close(round.ready)
	}
	ready := round.ready
	s.mu.Unlock()
	<-ready
	s.mu.Lock()
	response.Bundle = cloneCollectiveBundle(round.result)
	round.served++
	if round.served == s.WorldSize {
		delete(s.rounds, request.Bundle.Step)
	}
	s.mu.Unlock()
	return nil
}

func reduceCollectiveBundles(inputs map[int]CollectiveGradientBundle) (CollectiveGradientBundle, error) {
	var result CollectiveGradientBundle
	first := true
	for _, input := range inputs {
		if first {
			result = cloneCollectiveBundle(input)
			first = false
			continue
		}
		if input.Step != result.Step {
			return CollectiveGradientBundle{}, errors.New("steps colectivos incompatibles")
		}
		var err error
		if len(result.Experts) > 0 || len(input.Experts) > 0 {
			result.Experts, err = ReduceExpertGradientBatches(result.Experts, input.Experts)
			if err != nil {
				return CollectiveGradientBundle{}, err
			}
		}
		if len(result.Router.Layers) > 0 || len(input.Router.Layers) > 0 {
			result.Router, err = ReduceRouterGradientBatches(result.Router, input.Router)
			if err != nil {
				return CollectiveGradientBundle{}, err
			}
		}
		if len(result.Attention.Layers) > 0 || len(input.Attention.Layers) > 0 {
			result.Attention, err = ReduceAttentionGradientBatches(result.Attention, input.Attention)
			if err != nil {
				return CollectiveGradientBundle{}, err
			}
		}
		if len(result.Core.Norms) > 0 || len(input.Core.Norms) > 0 {
			result.Core, err = ReduceEmbeddingRMSNormGradientBatches(result.Core, input.Core)
			if err != nil {
				return CollectiveGradientBundle{}, err
			}
		}
	}
	return result, nil
}

func cloneCollectiveBundle(input CollectiveGradientBundle) CollectiveGradientBundle {
	result := CollectiveGradientBundle{Step: input.Step, Experts: make(map[int]ExpertGradientBatch), Router: RouterGradientBatch{Step: input.Router.Step, Layers: make(map[int]RouterGradient)}, Attention: AttentionGradientBatch{Step: input.Attention.Step, Layers: make(map[int]AttentionGradient)}, Core: cloneCoreBatch(input.Core)}
	for shard, batch := range input.Experts {
		result.Experts[shard] = ExpertGradientBatch{Step: batch.Step, Gradients: make(map[int]DenseExpertGradient)}
		for expert, gradient := range batch.Gradients {
			result.Experts[shard].Gradients[expert] = cloneDenseExpertGradient(gradient)
		}
	}
	for layer, gradient := range input.Router.Layers {
		result.Router.Layers[layer] = cloneRouterGradient(gradient)
	}
	for layer, gradient := range input.Attention.Layers {
		result.Attention.Layers[layer] = cloneAttentionGradient(gradient)
	}
	return result
}

// RPCCollectiveClient envía contribuciones a un servidor AllReduce.
type RPCCollectiveClient struct {
	Client *rpc.Client
	Rank   int
}

func DialCollective(address string, rank int) (*RPCCollectiveClient, error) {
	client, err := rpc.Dial("tcp", address)
	if err != nil {
		return nil, fmt.Errorf("conectar colectivo: %w", err)
	}
	return &RPCCollectiveClient{Client: client, Rank: rank}, nil
}

func (c *RPCCollectiveClient) AllReduce(ctx context.Context, bundle CollectiveGradientBundle) (CollectiveGradientBundle, error) {
	if c == nil || c.Client == nil {
		return CollectiveGradientBundle{}, errors.New("cliente colectivo inválido")
	}
	if ctx == nil {
		return CollectiveGradientBundle{}, errors.New("contexto colectivo nulo")
	}
	request := CollectiveSubmitRequest{Rank: c.Rank, Bundle: bundle}
	var response CollectiveSubmitResponse
	done := make(chan error, 1)
	go func() { done <- c.Client.Call("CollectiveServer.Submit", request, &response) }()
	select {
	case err := <-done:
		if err != nil {
			return CollectiveGradientBundle{}, err
		}
		return response.Bundle, nil
	case <-ctx.Done():
		return CollectiveGradientBundle{}, ctx.Err()
	}
}

func (c *RPCCollectiveClient) Close() error {
	if c == nil || c.Client == nil {
		return nil
	}
	return c.Client.Close()
}

// ServeCollectiveContext publica el servidor colectivo sobre una conexión TCP.
func ServeCollectiveContext(ctx context.Context, listener net.Listener, collective *CollectiveServer) error {
	if ctx == nil || listener == nil || collective == nil {
		return errors.New("servidor colectivo incompleto")
	}
	server := rpc.NewServer()
	if err := server.RegisterName("CollectiveServer", collective); err != nil {
		return err
	}
	closed := make(chan struct{})
	defer close(closed)
	go func() {
		select {
		case <-ctx.Done():
			_ = listener.Close()
		case <-closed:
		}
	}()
	for {
		connection, err := listener.Accept()
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return err
		}
		go server.ServeConn(connection)
	}
}
