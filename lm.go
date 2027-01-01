package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
)

// TransformerLM conecta BPE, embeddings, stack causal y una cabeza de salida
// atada a la matriz de embeddings.
type TransformerLM struct {
	Tokenizer                *BPETokenizer
	VocabSize                int
	Dim                      int
	Embeddings               []float64
	Stack                    *TransformerStack
	MoELoadBalanceLossWeight float64
	MoERouterZLossWeight     float64
	MoERouterOptimizer       *MoERouterOptimizer
	MoEAttentionOptimizer    *MoEAttentionOptimizer
	MoECoreOptimizer         *MoECoreOptimizer
}

func NewTransformerLM(config AttentionConfig, layers, intermediate int, seed int64) (*TransformerLM, error) {
	return NewTransformerLMWithTokenizer(config, layers, intermediate, seed, NewBPETokenizer())
}

// NewTransformerLMWithMoE habilita expertos locales sin cambiar la API densa.
func NewTransformerLMWithMoE(config AttentionConfig, layers, intermediate int, moeConfig MoEConfig, seed int64) (*TransformerLM, error) {
	return NewTransformerLMWithTokenizerAndStack(config, layers, intermediate, seed, NewBPETokenizer(), true, moeConfig)
}

func NewTransformerLMWithTokenizer(config AttentionConfig, layers, intermediate int, seed int64, tokenizer *BPETokenizer) (*TransformerLM, error) {
	return NewTransformerLMWithTokenizerAndStack(config, layers, intermediate, seed, tokenizer, false, MoEConfig{})
}

func NewTransformerLMWithTokenizerAndStack(config AttentionConfig, layers, intermediate int, seed int64, tokenizer *BPETokenizer, useMoE bool, moeConfig MoEConfig) (*TransformerLM, error) {
	var err error
	config, err = normalizeAttentionConfig(config)
	if err != nil {
		return nil, err
	}
	if tokenizer == nil {
		tokenizer = NewBPETokenizer()
	}
	if err := tokenizer.Validate(); err != nil {
		return nil, err
	}
	var stack *TransformerStack
	if useMoE {
		stack, err = NewTransformerStackWithMoE(layers, config, intermediate, moeConfig, seed+1)
	} else {
		stack, err = NewTransformerStack(layers, config, intermediate, seed+1)
	}
	if err != nil {
		return nil, err
	}
	lm := &TransformerLM{
		Tokenizer:                tokenizer,
		VocabSize:                len(tokenizer.Vocab),
		Dim:                      config.Dim,
		Embeddings:               make([]float64, len(tokenizer.Vocab)*config.Dim),
		Stack:                    stack,
		MoELoadBalanceLossWeight: 0.01,
		MoERouterZLossWeight:     0.001,
	}
	if useMoE {
		lm.MoERouterOptimizer = NewMoERouterOptimizer()
		lm.MoEAttentionOptimizer = NewMoEAttentionOptimizer()
		lm.MoECoreOptimizer = NewMoECoreOptimizer()
	}
	r := rand.New(rand.NewSource(seed))
	scale := 1 / math.Sqrt(float64(config.Dim))
	for i := range lm.Embeddings {
		lm.Embeddings[i] = (r.Float64()*2 - 1) * scale
	}
	return lm, nil
}

// positionalValue is a fixed sinusoidal position embedding. RoPE is also
// applied inside attention to encode relative positions.
func positionalValue(position, dimension, modelDim int) float64 {
	frequency := math.Pow(10000, -float64(2*(dimension/2))/float64(modelDim))
	angle := float64(position) * frequency
	if dimension%2 == 0 {
		return math.Sin(angle)
	}
	return math.Cos(angle)
}

func (m *TransformerLM) embedding(token int, position int) []float64 {
	vector := make([]float64, m.Dim)
	if token < 0 || token >= m.VocabSize {
		token = 0
	}
	copy(vector, m.Embeddings[token*m.Dim:(token+1)*m.Dim])
	for d := 0; d < m.Dim; d++ {
		vector[d] += positionalValue(position, d, m.Dim)
	}
	return vector
}

func (m *TransformerLM) Forward(tokens []int) [][]float64 {
	inputs := make([][]float64, len(tokens))
	for i, token := range tokens {
		inputs[i] = m.embedding(token, i)
	}
	return m.Stack.Forward(inputs)
}

func (m *TransformerLM) logits(state []float64) []float64 {
	logits := make([]float64, m.VocabSize)
	for token := 0; token < m.VocabSize; token++ {
		for i := 0; i < m.Dim; i++ {
			logits[token] += state[i] * m.Embeddings[token*m.Dim+i]
		}
	}
	return logits
}

func (m *TransformerLM) nextLogits(cache *TransformerCache, token, position int) []float64 {
	return m.logits(m.Stack.Append(cache, m.embedding(token, position), position))
}

// Generate mantiene la API síncrona y delega en la versión cancelable.
func (m *TransformerLM) Generate(prompt string, length int, temperature float64, seed int64) string {
	generated, _ := m.GenerateContext(context.Background(), prompt, length, temperature, seed)
	return generated
}

// GenerateContext permite detener la generación entre tokens y durante el
// procesamiento del prompt. Devuelve prompt + continuación, igual que Generate.
func (m *TransformerLM) GenerateContext(ctx context.Context, prompt string, length int, temperature float64, seed int64) (string, error) {
	if ctx == nil {
		return "", errors.New("el contexto es obligatorio")
	}
	if m == nil || m.Tokenizer == nil || m.Stack == nil {
		return "", errors.New("el Transformer no está inicializado")
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if length < 0 {
		length = 0
	}
	if temperature <= 0 || math.IsNaN(temperature) || math.IsInf(temperature, 0) {
		temperature = 1
	}

	tokens := m.Tokenizer.Encode(prompt)
	cache := m.Stack.NewCache()
	logits := make([]float64, m.VocabSize)
	for position, token := range tokens {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		logits = m.nextLogits(cache, token, position)
	}
	if len(tokens) == 0 {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		logits = m.nextLogits(cache, 0, 0)
	}
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < length; i++ {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		// Softmax estable: primero se resta el máximo y recién después se
		// divide por temperatura, evitando overflow con temperaturas muy bajas.
		maxLogit := math.Inf(-1)
		for token, value := range logits {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return "", fmt.Errorf("logit no finito para el token %d", token)
			}
			if value > maxLogit {
				maxLogit = value
			}
		}
		if math.IsInf(maxLogit, 0) {
			return "", errors.New("el modelo no produjo logits utilizables")
		}
		weights := make([]float64, len(logits))
		sum := 0.0
		for token, value := range logits {
			weights[token] = math.Exp((value - maxLogit) / temperature)
			sum += weights[token]
		}
		if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
			return "", errors.New("no se pudo normalizar la distribución de generación")
		}
		choice := r.Float64() * sum
		next := len(weights) - 1
		for token, weight := range weights {
			choice -= weight
			if choice < 0 {
				next = token
				break
			}
		}
		tokens = append(tokens, next)
		logits = m.nextLogits(cache, next, len(tokens)-1)
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return m.Tokenizer.Decode(tokens), nil
}
