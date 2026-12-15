package main

import (
	"math"
	"math/rand"
)

// AttentionConfig controla una capa de atención causal. KVHeads menor que Heads
// activa Grouped-Query Attention: varios heads de consulta comparten K y V.
type AttentionConfig struct {
	Dim     int
	Heads   int
	KVHeads int
	RoPE    RotaryEmbedding
}

type MaskedSelfAttention struct {
	Config         AttentionConfig
	Norm           RMSNorm
	WQ, WK, WV, WO []float64
}

type KVCache struct {
	Keys   [][][]float64 // [kv-head][position][head-dim]
	Values [][][]float64
}

func NewMaskedSelfAttention(config AttentionConfig, seed int64) *MaskedSelfAttention {
	if config.Heads < 1 {
		config.Heads = 1
	}
	if config.KVHeads < 1 || config.KVHeads > config.Heads {
		config.KVHeads = config.Heads
	}
	if config.Dim < config.Heads {
		config.Dim = config.Heads
	}
	config.Dim -= config.Dim % config.Heads
	if config.Dim == 0 {
		config.Dim = config.Heads
	}
	if config.RoPE.Base <= 1 {
		config.RoPE = NewRotaryEmbedding(10000)
	}
	a := &MaskedSelfAttention{Config: config, Norm: NewRMSNorm(config.Dim, 1e-6)}
	a.WQ = make([]float64, config.Dim*config.Dim)
	a.WK = make([]float64, config.Dim*config.Dim)
	a.WV = make([]float64, config.Dim*config.Dim)
	a.WO = make([]float64, config.Dim*config.Dim)
	r := rand.New(rand.NewSource(seed))
	scale := 1 / math.Sqrt(float64(config.Dim))
	for _, matrix := range [][]float64{a.WQ, a.WK, a.WV, a.WO} {
		for i := range matrix {
			matrix[i] = (r.Float64()*2 - 1) * scale
		}
	}
	return a
}

func (a *MaskedSelfAttention) NewCache() *KVCache {
	keys := make([][][]float64, a.Config.KVHeads)
	values := make([][][]float64, a.Config.KVHeads)
	return &KVCache{Keys: keys, Values: values}
}

func (a *MaskedSelfAttention) project(x, matrix []float64) []float64 {
	out := make([]float64, a.Config.Dim)
	for i := 0; i < a.Config.Dim; i++ {
		for j := 0; j < a.Config.Dim; j++ {
			out[i] += x[j] * matrix[j*a.Config.Dim+i]
		}
	}
	return out
}

func (a *MaskedSelfAttention) attend(q []float64, cache *KVCache, position int) []float64 {
	headDim := a.Config.Dim / a.Config.Heads
	out := make([]float64, a.Config.Dim)
	groups := a.Config.Heads / a.Config.KVHeads
	for head := 0; head < a.Config.Heads; head++ {
		kvHead := head / groups
		scores := make([]float64, len(cache.Keys[kvHead]))
		maxScore := math.Inf(-1)
		for pos, key := range cache.Keys[kvHead] {
			// El cache solo contiene pasado y presente; esta es la máscara causal.
			score := 0.0
			for d := 0; d < headDim; d++ {
				score += q[head*headDim+d] * key[d]
			}
			scores[pos] = score / math.Sqrt(float64(headDim))
			if scores[pos] > maxScore {
				maxScore = scores[pos]
			}
		}
		normalizer := 0.0
		for i := range scores {
			scores[i] = math.Exp(scores[i] - maxScore)
			normalizer += scores[i]
		}
		for i := range scores {
			scores[i] /= normalizer
		}
		for pos, value := range cache.Values[kvHead] {
			for d := 0; d < headDim; d++ {
				out[head*headDim+d] += scores[pos] * value[d]
			}
		}
	}
	result := make([]float64, a.Config.Dim)
	for i := 0; i < a.Config.Dim; i++ {
		for j := 0; j < a.Config.Dim; j++ {
			result[i] += out[j] * a.WO[j*a.Config.Dim+i]
		}
	}
	_ = position
	return result
}

// Forward procesa una secuencia completa con máscara causal: la salida en t
// solo usa posiciones <= t. Devuelve una salida por posición.
func (a *MaskedSelfAttention) Forward(sequence [][]float64) [][]float64 {
	cache := a.NewCache()
	outputs := make([][]float64, len(sequence))
	for position, input := range sequence {
		outputs[position] = a.Append(cache, input, position)
	}
	return outputs
}

// Append añade un token al KV cache y calcula únicamente su salida. Es la ruta
// eficiente para generación autoregresiva y evita recalcular el prefijo.
func (a *MaskedSelfAttention) Append(cache *KVCache, input []float64, position int) []float64 {
	// Pre-Norm: la subcapa ve RMSNorm(x), mientras que el residual conserva x.
	normalized := a.Norm.Apply(input)
	q := a.project(normalized, a.WQ)
	key := a.project(normalized, a.WK)
	value := a.project(normalized, a.WV)
	headDim := a.Config.Dim / a.Config.Heads
	groups := a.Config.Heads / a.Config.KVHeads
	for head := 0; head < a.Config.KVHeads; head++ {
		keyHead := append([]float64(nil), key[head*groups*headDim:(head*groups+1)*headDim]...)
		valueHead := append([]float64(nil), value[head*groups*headDim:(head*groups+1)*headDim]...)
		a.Config.RoPE.Apply(keyHead, position)
		cache.Keys[head] = append(cache.Keys[head], keyHead)
		cache.Values[head] = append(cache.Values[head], valueHead)
	}
	for head := 0; head < a.Config.Heads; head++ {
		a.Config.RoPE.Apply(q[head*headDim:(head+1)*headDim], position)
	}
	return addResidual(input, a.attend(q, cache, position))
}
