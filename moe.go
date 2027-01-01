package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"net"
	"net/rpc"
	"sort"
	"sync"
	"time"
)

// MoEConfig describe un presupuesto de expertos sin materializar todos sus
// parámetros. Esto permite representar configuraciones de escala extrema, como
// 10T, mientras cada worker solo carga sus expertos asignados.
type MoEConfig struct {
	NumExperts      int
	ExpertsPerToken int
	ModelDim        int
	ExpertHiddenDim int
	CapacityFactor  float64
	TotalParameters uint64
	NumShards       int
}

func New10TMoEConfig() MoEConfig {
	// 2,048 * 3 * 16,384 * 99,341 = 9,999,992,487,936 parámetros
	// en los expertos SwiGLU, antes de sumar router, atención y normas.
	return MoEConfig{NumExperts: 2048, ExpertsPerToken: 2, ModelDim: 16384, ExpertHiddenDim: 99341, CapacityFactor: 1.25, TotalParameters: 10_000_000_000_000, NumShards: 256}
}

func (c MoEConfig) Validate() error {
	if c.NumExperts < 1 || c.ExpertsPerToken < 1 || c.ExpertsPerToken > c.NumExperts {
		return errors.New("configuración MoE: expertos o top-k inválidos")
	}
	if c.ModelDim < 1 || c.ExpertHiddenDim < 1 {
		return errors.New("configuración MoE: dimensiones inválidas")
	}
	if c.CapacityFactor < 1 {
		return errors.New("configuración MoE: capacity factor debe ser >= 1")
	}
	if c.NumShards < 1 || c.NumShards > c.NumExperts {
		return errors.New("configuración MoE: shards inválidos")
	}
	return nil
}

func (c MoEConfig) ExpertsPerShard() int          { return (c.NumExperts + c.NumShards - 1) / c.NumShards }
func (c MoEConfig) ShardForExpert(expert int) int { return expert * c.NumShards / c.NumExperts }
func (c MoEConfig) ExpertsInShard(shard int) int {
	if shard < 0 || shard >= c.NumShards {
		return 0
	}
	count := 0
	for expert := 0; expert < c.NumExperts; expert++ {
		if c.ShardForExpert(expert) == shard {
			count++
		}
	}
	return count
}
func (c MoEConfig) ParametersPerExpert() uint64 {
	return uint64(3) * uint64(c.ModelDim) * uint64(c.ExpertHiddenDim)
}
func (c MoEConfig) ExpertParameterCount() uint64 {
	return uint64(c.NumExperts) * c.ParametersPerExpert()
}
func (c MoEConfig) ParametersPerShard() uint64 {
	return uint64(c.ExpertsInShard(0)) * c.ParametersPerExpert()
}
func (c MoEConfig) ParametersForShard(shard int) uint64 {
	return uint64(c.ExpertsInShard(shard)) * c.ParametersPerExpert()
}

// RouteAssignment es una arista token->experto. Weight es la probabilidad
// normalizada del router usada al combinar las salidas de top-k expertos.
type RouteAssignment struct {
	Token, Expert int
	Weight        float64
}

type Router struct {
	Config  MoEConfig
	Weights []float64
	Bias    []float64
}

func NewRouter(config MoEConfig, seed int64) *Router {
	r := rand.New(rand.NewSource(seed))
	router := &Router{Config: config, Weights: make([]float64, config.ModelDim*config.NumExperts), Bias: make([]float64, config.NumExperts)}
	scale := 1 / math.Sqrt(float64(config.ModelDim))
	for i := range router.Weights {
		router.Weights[i] = (r.Float64()*2 - 1) * scale
	}
	return router
}

func (r *Router) Route(tokens [][]float64) ([]RouteAssignment, float64) {
	capacity := int(math.Ceil(r.Config.CapacityFactor * float64(max(1, len(tokens)*r.Config.ExpertsPerToken)) / float64(r.Config.NumExperts)))
	used := make([]int, r.Config.NumExperts)
	assignments := make([]RouteAssignment, 0, len(tokens)*r.Config.ExpertsPerToken)
	loads := make([]float64, r.Config.NumExperts)
	for token, vector := range tokens {
		type scored struct {
			expert int
			score  float64
		}
		scores := make([]scored, r.Config.NumExperts)
		for expert := range scores {
			score := r.Bias[expert]
			for d := 0; d < min(len(vector), r.Config.ModelDim); d++ {
				score += vector[d] * r.Weights[d*r.Config.NumExperts+expert]
			}
			scores[expert] = scored{expert, score}
		}
		sort.Slice(scores, func(i, j int) bool {
			if scores[i].score == scores[j].score {
				return scores[i].expert < scores[j].expert
			}
			return scores[i].score > scores[j].score
		})
		top := scores[:r.Config.ExpertsPerToken]
		maxScore := top[0].score
		denominator := 0.0
		probabilities := make([]float64, len(top))
		for i, item := range top {
			probabilities[i] = math.Exp(item.score - maxScore)
			denominator += probabilities[i]
		}
		for i := range probabilities {
			probabilities[i] /= denominator
			loads[top[i].expert] += probabilities[i]
		}
		for i, item := range top {
			if used[item.expert] >= capacity {
				continue
			}
			used[item.expert]++
			assignments = append(assignments, RouteAssignment{Token: token, Expert: item.expert, Weight: probabilities[i]})
		}
	}
	mean := float64(len(tokens)*r.Config.ExpertsPerToken) / float64(r.Config.NumExperts)
	balance := 0.0
	for _, load := range loads {
		delta := load - mean
		balance += delta * delta
	}
	return assignments, balance / float64(r.Config.NumExperts)
}

// Expert es la interfaz mínima que debe implementar un worker de expertos.
type Expert interface{ Forward([]float64) []float64 }

type DenseExpert struct {
	Dim, Hidden       int
	WUp, WGate, WDown []float64
}

func NewDenseExpert(dim, hidden int, seed int64) *DenseExpert {
	r := rand.New(rand.NewSource(seed))
	e := &DenseExpert{Dim: dim, Hidden: hidden, WUp: make([]float64, dim*hidden), WGate: make([]float64, dim*hidden), WDown: make([]float64, hidden*dim)}
	scale := 1 / math.Sqrt(float64(dim))
	for _, w := range [][]float64{e.WUp, e.WGate, e.WDown} {
		for i := range w {
			w[i] = (r.Float64()*2 - 1) * scale
		}
	}
	return e
}
func (e *DenseExpert) Forward(input []float64) []float64 {
	up := make([]float64, e.Hidden)
	gate := make([]float64, e.Hidden)
	for h := 0; h < e.Hidden; h++ {
		for d := 0; d < e.Dim; d++ {
			up[h] += input[d] * e.WUp[d*e.Hidden+h]
			gate[h] += input[d] * e.WGate[d*e.Hidden+h]
		}
		gate[h] = silu(gate[h])
		up[h] *= gate[h]
	}
	out := make([]float64, e.Dim)
	for d := 0; d < e.Dim; d++ {
		for h := 0; h < e.Hidden; h++ {
			out[d] += up[h] * e.WDown[h*e.Dim+d]
		}
	}
	return out
}

type ExpertShard struct {
	ID      int
	Experts map[int]Expert
}

func NewExpertShard(id int, config MoEConfig, seed int64) *ExpertShard {
	shard := &ExpertShard{ID: id, Experts: make(map[int]Expert)}
	for expert := 0; expert < config.NumExperts; expert++ {
		if config.ShardForExpert(expert) == id {
			shard.Experts[expert] = NewDenseExpert(config.ModelDim, config.ExpertHiddenDim, seed+int64(expert))
		}
	}
	return shard
}

// ExpertItem y ExpertBatch forman el protocolo de dispatch All-to-All.
type ExpertItem struct {
	Token, Expert int
	Vector        []float64
}
type ExpertResult struct {
	Token, Expert int
	Vector        []float64
}
type ExpertBatch struct{ Items []ExpertItem }
type ExpertBatchResult struct{ Results []ExpertResult }

type MoETransport interface {
	Exchange(context.Context, map[int]ExpertBatch) (map[int]ExpertBatchResult, error)
}

type LocalTransport struct{ Shards map[int]*ExpertShard }

func (t *LocalTransport) Exchange(ctx context.Context, batches map[int]ExpertBatch) (map[int]ExpertBatchResult, error) {
	if ctx == nil {
		return nil, errors.New("contexto de transporte nulo")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	results := make(map[int]ExpertBatchResult, len(batches))
	var lock sync.Mutex
	var wg sync.WaitGroup
	var first error
	for shardID, batch := range batches {
		wg.Add(1)
		go func(id int, b ExpertBatch) {
			defer wg.Done()
			if err := ctx.Err(); err != nil {
				lock.Lock()
				if first == nil {
					first = err
				}
				lock.Unlock()
				return
			}
			shard := t.Shards[id]
			if shard == nil {
				lock.Lock()
				if first == nil {
					first = fmt.Errorf("shard %d no disponible", id)
				}
				lock.Unlock()
				return
			}
			result := ExpertBatchResult{}
			for _, item := range b.Items {
				if err := ctx.Err(); err != nil {
					lock.Lock()
					if first == nil {
						first = err
					}
					lock.Unlock()
					return
				}
				expert := shard.Experts[item.Expert]
				if expert == nil {
					lock.Lock()
					if first == nil {
						first = fmt.Errorf("experto %d no disponible en shard %d", item.Expert, id)
					}
					lock.Unlock()
					return
				}
				result.Results = append(result.Results, ExpertResult{Token: item.Token, Expert: item.Expert, Vector: expert.Forward(item.Vector)})
			}
			lock.Lock()
			results[id] = result
			lock.Unlock()
		}(shardID, batch)
	}
	wg.Wait()
	return results, first
}

// RPCExpertWorker permite ejecutar un ExpertShard y actualizarlo en otro
// proceso o nodo.
type RPCExpertWorker struct {
	Shard     *ExpertShard
	Optimizer *ExpertShardOptimizer
}

func (w *RPCExpertWorker) Health(_ struct{}, healthy *bool) error {
	if w == nil || w.Shard == nil {
		return errors.New("worker sin shard")
	}
	*healthy = true
	return nil
}

func (w *RPCExpertWorker) Forward(batch ExpertBatch, result *ExpertBatchResult) error {
	if w.Shard == nil {
		return errors.New("worker sin shard")
	}
	for _, item := range batch.Items {
		expert := w.Shard.Experts[item.Expert]
		if expert == nil {
			return fmt.Errorf("experto %d no disponible", item.Expert)
		}
		result.Results = append(result.Results, ExpertResult{Token: item.Token, Expert: item.Expert, Vector: expert.Forward(item.Vector)})
	}
	return nil
}

type RPCTransport struct {
	Clients    map[int]*rpc.Client
	RetryLimit int
	Collective *RPCCollectiveClient
}

// Health verifica todos los workers antes de comenzar un dispatch.
func (t *RPCTransport) Health(ctx context.Context) error {
	if ctx == nil {
		return errors.New("contexto RPC nulo")
	}
	for shard, client := range t.Clients {
		if client == nil {
			return fmt.Errorf("RPC client para shard %d no disponible", shard)
		}
		var healthy bool
		if err := t.callWithRetry(ctx, client, "RPCExpertWorker.Health", struct{}{}, &healthy); err != nil {
			return fmt.Errorf("health check del shard %d: %w", shard, err)
		}
		if !healthy {
			return fmt.Errorf("shard %d reportó estado no saludable", shard)
		}
	}
	return nil
}

// Close libera todas las conexiones de los workers RPC. Es seguro llamarlo
// varias veces; devuelve el primer error de cierre que encuentre.
func (t *RPCTransport) Close() error {
	if t == nil {
		return nil
	}
	var first error
	if t.Collective != nil {
		if err := t.Collective.Close(); err != nil {
			first = fmt.Errorf("cerrar conexión colectiva: %w", err)
		}
	}
	for shard, client := range t.Clients {
		if client == nil {
			continue
		}
		if err := client.Close(); err != nil && first == nil {
			first = fmt.Errorf("cerrar conexión del shard %d: %w", shard, err)
		}
	}
	return first
}

func DialRPCShards(addresses map[int]string) (*RPCTransport, error) {
	transport := &RPCTransport{Clients: make(map[int]*rpc.Client, len(addresses))}
	for shard, address := range addresses {
		client, err := rpc.Dial("tcp", address)
		if err != nil {
			for _, opened := range transport.Clients {
				_ = opened.Close()
			}
			return nil, fmt.Errorf("conectar shard %d: %w", shard, err)
		}
		transport.Clients[shard] = client
	}
	return transport, nil
}

// ServeExpertShardContext expone un worker por TCP y cierra el listener cuando
// ctx termina. Cada proceso carga solo su subconjunto de expertos.
func ServeExpertShardContext(ctx context.Context, listener net.Listener, shard *ExpertShard) error {
	if ctx == nil {
		return errors.New("contexto del worker nulo")
	}
	if listener == nil {
		return errors.New("listener del worker nulo")
	}
	server := rpc.NewServer()
	if err := server.RegisterName("RPCExpertWorker", &RPCExpertWorker{Shard: shard, Optimizer: NewExpertShardOptimizer(shard)}); err != nil {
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

// ServeExpertShard conserva la API original para workers que viven hasta que
// el listener se cierre externamente.
func ServeExpertShard(listener net.Listener, shard *ExpertShard) error {
	return ServeExpertShardContext(context.Background(), listener, shard)
}

func (t *RPCTransport) Exchange(ctx context.Context, batches map[int]ExpertBatch) (map[int]ExpertBatchResult, error) {
	if ctx == nil {
		return nil, errors.New("contexto RPC nulo")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	results := make(map[int]ExpertBatchResult)
	var lock sync.Mutex
	var wg sync.WaitGroup
	var first error
	for id, batch := range batches {
		client := t.Clients[id]
		if client == nil {
			return nil, fmt.Errorf("RPC client para shard %d no disponible", id)
		}
		wg.Add(1)
		go func(shard int, c *rpc.Client, b ExpertBatch) {
			defer wg.Done()
			done := make(chan error, 1)
			var result ExpertBatchResult
			go func() { done <- t.callWithRetry(ctx, c, "RPCExpertWorker.Forward", b, &result) }()
			select {
			case err := <-done:
				if err != nil {
					lock.Lock()
					if first == nil {
						first = err
					}
					lock.Unlock()
					return
				}
			case <-ctx.Done():
				lock.Lock()
				if first == nil {
					first = ctx.Err()
				}
				lock.Unlock()
				return
			}
			lock.Lock()
			results[shard] = result
			lock.Unlock()
		}(id, client, batch)
	}
	wg.Wait()
	return results, first
}

func (t *RPCTransport) callWithRetry(ctx context.Context, client *rpc.Client, method string, request, response any) error {
	attempts := t.RetryLimit + 1
	if attempts < 1 {
		attempts = 1
	}
	var last error
	for attempt := 0; attempt < attempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := client.Call(method, request, response); err == nil {
			return nil
		} else {
			last = err
		}
		if attempt+1 < attempts {
			timer := time.NewTimer(10 * time.Millisecond)
			select {
			case <-ctx.Done():
				if !timer.Stop() {
					<-timer.C
				}
				return ctx.Err()
			case <-timer.C:
			}
		}
	}
	return last
}

type MoERuntime struct {
	Config    MoEConfig
	Router    *Router
	Transport MoETransport
}

func NewLocalMoERuntime(config MoEConfig, seed int64) (*MoERuntime, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	shards := make(map[int]*ExpertShard)
	for id := 0; id < config.NumShards; id++ {
		shards[id] = NewExpertShard(id, config, seed+int64(id)*1000003)
	}
	return &MoERuntime{Config: config, Router: NewRouter(config, seed), Transport: &LocalTransport{Shards: shards}}, nil
}

// NewRemoteMoERuntime crea únicamente el router y el transporte. Los pesos
// reales se materializan en cada worker mediante NewExpertShard(shardID,...),
// por lo que el coordinador no reserva los 10T parámetros.
func NewRemoteMoERuntime(config MoEConfig, seed int64, transport MoETransport) (*MoERuntime, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if transport == nil {
		return nil, errors.New("transporte MoE requerido")
	}
	return &MoERuntime{Config: config, Router: NewRouter(config, seed), Transport: transport}, nil
}

func (m *MoERuntime) Forward(ctx context.Context, tokens [][]float64) ([][]float64, float64, error) {
	if ctx == nil {
		return nil, 0, errors.New("contexto MoE nulo")
	}
	for i, token := range tokens {
		if len(token) != m.Config.ModelDim {
			return nil, 0, fmt.Errorf("token %d tiene dimensión %d; se esperaba %d", i, len(token), m.Config.ModelDim)
		}
		for d, value := range token {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return nil, 0, fmt.Errorf("token %d contiene un valor no finito en la dimensión %d", i, d)
			}
		}
	}
	assignments, balance := m.Router.Route(tokens)
	batches := make(map[int]ExpertBatch)
	for _, a := range assignments {
		shard := m.Config.ShardForExpert(a.Expert)
		batches[shard] = ExpertBatch{Items: append(batches[shard].Items, ExpertItem{Token: a.Token, Expert: a.Expert, Vector: tokens[a.Token]})}
	}
	responses, err := m.Transport.Exchange(ctx, batches)
	if err != nil {
		return nil, balance, err
	}
	output := make([][]float64, len(tokens))
	for i := range output {
		output[i] = make([]float64, m.Config.ModelDim)
	}
	weights := make(map[[2]int]float64)
	for _, a := range assignments {
		weights[[2]int{a.Token, a.Expert}] = a.Weight
	}
	for _, batch := range responses {
		for _, result := range batch.Results {
			weight := weights[[2]int{result.Token, result.Expert}]
			for d, value := range result.Vector {
				output[result.Token][d] += weight * value
			}
		}
	}
	return output, balance, nil
}
