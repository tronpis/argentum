package main

import (
	"math"
	"math/rand"
)

// TransformerLM conecta tokenizer, embeddings, stack Transformer y una cabeza de
// salida atada a la matriz de embeddings. Está diseñado para inferencia causal.
type TransformerLM struct {
	Tokenizer  Tokenizer
	VocabSize  int
	Dim        int
	Embeddings []float64
	Stack      *TransformerStack
}

func NewTransformerLM(config AttentionConfig, layers, intermediate int, seed int64) (*TransformerLM, error) {
	stack, err := NewTransformerStack(layers, config, intermediate, seed+1)
	if err != nil {
		return nil, err
	}
	lm := &TransformerLM{Tokenizer: NewByteTokenizer(), VocabSize: vocabSize, Dim: config.Dim, Embeddings: make([]float64, vocabSize*config.Dim), Stack: stack}
	r := rand.New(rand.NewSource(seed))
	scale := 1 / math.Sqrt(float64(config.Dim))
	for i := range lm.Embeddings {
		lm.Embeddings[i] = (r.Float64()*2 - 1) * scale
	}
	return lm, nil
}

func (m *TransformerLM) embedding(token byte) []float64 {
	vector := make([]float64, m.Dim)
	copy(vector, m.Embeddings[int(token)*m.Dim:int(token+1)*m.Dim])
	return vector
}

func (m *TransformerLM) Forward(tokens []byte) [][]float64 {
	inputs := make([][]float64, len(tokens))
	for i, token := range tokens {
		inputs[i] = m.embedding(token)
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

func (m *TransformerLM) nextLogits(cache *TransformerCache, token byte, position int) []float64 {
	return m.logits(m.Stack.Append(cache, m.embedding(token), position))
}

func (m *TransformerLM) Generate(prompt string, length int, temperature float64, seed int64) string {
	if temperature <= 0 {
		temperature = 1
	}
	tokens := m.Tokenizer.Encode(prompt)
	cache := m.Stack.NewCache()
	logits := make([]float64, m.VocabSize)
	for position, token := range tokens {
		logits = m.nextLogits(cache, token, position)
	}
	if len(tokens) == 0 {
		logits = m.nextLogits(cache, 0, 0)
	}
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < length; i++ {
		maxLogit := math.Inf(-1)
		scaled := make([]float64, len(logits))
		for token := range logits {
			scaled[token] = logits[token] / temperature
			if scaled[token] > maxLogit {
				maxLogit = scaled[token]
			}
		}
		probabilities := make([]float64, m.VocabSize)
		sum := 0.0
		for token := range probabilities {
			probabilities[token] = math.Exp(scaled[token] - maxLogit)
			sum += probabilities[token]
		}
		choice := r.Float64() * sum
		next := 0
		for token, probability := range probabilities {
			choice -= probability
			if choice <= 0 {
				next = token
				break
			}
		}
		tokens = append(tokens, byte(next))
		logits = m.nextLogits(cache, byte(next), len(tokens)-1)
	}
	return m.Tokenizer.Decode(tokens)
}
