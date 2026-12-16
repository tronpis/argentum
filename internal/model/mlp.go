// Package model contains IA-GO's first neural language model.
// This is a small next-token MLP with learned embeddings and manual backpropagation.
// Every tensor operation is implemented in Go using the standard library only.
package model

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
)

type Config struct {
	Context  int `json:"context"`
	EmbedDim int `json:"embed_dim"`
	Hidden   int `json:"hidden"`
}

type State struct {
	Config     Config
	VocabSize  int
	Embeddings []float64
	W1         []float64
	B1         []float64
	W2         []float64
	B2         []float64
}

type Model struct {
	cfg        Config
	vocabSize  int
	embeddings []float64 // [vocabSize, embedDim]
	w1         []float64 // [hidden, context*embedDim]
	b1         []float64 // [hidden]
	w2         []float64 // [vocabSize, hidden]
	b2         []float64 // [vocabSize]
}

func New(vocabSize int, cfg Config, seed int64) (*Model, error) {
	if vocabSize < 5 {
		return nil, fmt.Errorf("el vocabulario debe tener al menos 5 tokens; recibido %d", vocabSize)
	}
	if cfg.Context < 1 || cfg.EmbedDim < 1 || cfg.Hidden < 1 {
		return nil, errors.New("context, embed_dim y hidden deben ser mayores que cero")
	}
	m := &Model{
		cfg: cfg, vocabSize: vocabSize,
		embeddings: make([]float64, vocabSize*cfg.EmbedDim),
		w1:         make([]float64, cfg.Hidden*cfg.Context*cfg.EmbedDim),
		b1:         make([]float64, cfg.Hidden),
		w2:         make([]float64, vocabSize*cfg.Hidden),
		b2:         make([]float64, vocabSize),
	}
	rng := rand.New(rand.NewSource(seed))
	for i := range m.embeddings {
		m.embeddings[i] = rng.NormFloat64() * 0.08
	}
	inputSize := cfg.Context * cfg.EmbedDim
	for i := range m.w1 {
		m.w1[i] = rng.NormFloat64() * math.Sqrt(1.0/float64(inputSize))
	}
	for i := range m.w2 {
		m.w2[i] = rng.NormFloat64() * math.Sqrt(1.0/float64(cfg.Hidden))
	}
	return m, nil
}

func (m *Model) Config() Config { return m.cfg }

func (m *Model) VocabSize() int { return m.vocabSize }

func (m *Model) State() State {
	return State{
		Config: m.cfg, VocabSize: m.vocabSize,
		Embeddings: append([]float64(nil), m.embeddings...),
		W1:         append([]float64(nil), m.w1...), B1: append([]float64(nil), m.b1...),
		W2: append([]float64(nil), m.w2...), B2: append([]float64(nil), m.b2...),
	}
}

func FromState(s State) (*Model, error) {
	m, err := New(s.VocabSize, s.Config, 1)
	if err != nil {
		return nil, err
	}
	if len(s.Embeddings) != len(m.embeddings) || len(s.W1) != len(m.w1) || len(s.B1) != len(m.b1) || len(s.W2) != len(m.w2) || len(s.B2) != len(m.b2) {
		return nil, errors.New("checkpoint incompatible: dimensiones de pesos incorrectas")
	}
	copy(m.embeddings, s.Embeddings)
	copy(m.w1, s.W1)
	copy(m.b1, s.B1)
	copy(m.w2, s.W2)
	copy(m.b2, s.B2)
	return m, nil
}

func (m *Model) normalizeContext(context []int) []int {
	result := make([]int, m.cfg.Context)
	start := m.cfg.Context - len(context)
	if start < 0 {
		context = context[-start:]
		start = 0
	}
	for i := range result {
		result[i] = 0
	}
	copy(result[start:], context)
	for i, id := range result {
		if id < 0 || id >= m.vocabSize {
			result[i] = 1
		}
	}
	return result
}

func (m *Model) forward(context []int) ([]float64, []float64) {
	ctx := m.normalizeContext(context)
	inputSize := m.cfg.Context * m.cfg.EmbedDim
	x := make([]float64, inputSize)
	for slot, tokenID := range ctx {
		base := tokenID * m.cfg.EmbedDim
		copy(x[slot*m.cfg.EmbedDim:(slot+1)*m.cfg.EmbedDim], m.embeddings[base:base+m.cfg.EmbedDim])
	}
	h := make([]float64, m.cfg.Hidden)
	for j := 0; j < m.cfg.Hidden; j++ {
		sum := m.b1[j]
		row := j * inputSize
		for k, value := range x {
			sum += m.w1[row+k] * value
		}
		h[j] = math.Tanh(sum)
	}
	logits := make([]float64, m.vocabSize)
	for token := 0; token < m.vocabSize; token++ {
		sum := m.b2[token]
		row := token * m.cfg.Hidden
		for j, value := range h {
			sum += m.w2[row+j] * value
		}
		logits[token] = sum
	}
	return logits, h
}

func softmax(logits []float64) []float64 {
	maxValue := logits[0]
	for _, value := range logits[1:] {
		if value > maxValue {
			maxValue = value
		}
	}
	probs := make([]float64, len(logits))
	total := 0.0
	for i, value := range logits {
		probs[i] = math.Exp(value - maxValue)
		total += probs[i]
	}
	for i := range probs {
		probs[i] /= total
	}
	return probs
}

// Train performs online cross-entropy training with manually calculated gradients.
// ids is a token sequence that already includes BOS and EOS markers.
func (m *Model) Train(ids []int, epochs int, learningRate float64) ([]float64, error) {
	if len(ids) < 2 {
		return nil, errors.New("se necesitan al menos dos tokens para entrenar")
	}
	if epochs < 1 {
		return nil, errors.New("epochs debe ser mayor que cero")
	}
	if learningRate <= 0 || math.IsNaN(learningRate) || math.IsInf(learningRate, 0) {
		return nil, errors.New("learning rate debe ser positivo y finito")
	}
	for _, id := range ids {
		if id < 0 || id >= m.vocabSize {
			return nil, fmt.Errorf("token fuera del vocabulario: %d", id)
		}
	}
	losses := make([]float64, 0, epochs)
	inputSize := m.cfg.Context * m.cfg.EmbedDim
	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := 0.0
		for targetPos := 1; targetPos < len(ids); targetPos++ {
			start := targetPos - m.cfg.Context
			context := make([]int, 0, m.cfg.Context)
			for pos := start; pos < targetPos; pos++ {
				if pos >= 0 {
					context = append(context, ids[pos])
				}
			}
			ctx := m.normalizeContext(context)
			logits, h := m.forward(context)
			probs := softmax(logits)
			target := ids[targetPos]
			totalLoss -= math.Log(math.Max(probs[target], 1e-12))

			dLogits := append([]float64(nil), probs...)
			dLogits[target] -= 1
			dH := make([]float64, m.cfg.Hidden)
			for token := 0; token < m.vocabSize; token++ {
				row := token * m.cfg.Hidden
				for j := 0; j < m.cfg.Hidden; j++ {
					dH[j] += m.w2[row+j] * dLogits[token]
					m.w2[row+j] -= learningRate * dLogits[token] * h[j]
				}
				m.b2[token] -= learningRate * dLogits[token]
			}
			dZ := make([]float64, m.cfg.Hidden)
			for j := range dZ {
				dZ[j] = dH[j] * (1 - h[j]*h[j])
			}
			dX := make([]float64, inputSize)
			for j := 0; j < m.cfg.Hidden; j++ {
				row := j * inputSize
				for k := 0; k < inputSize; k++ {
					dX[k] += m.w1[row+k] * dZ[j]
					// The input embedding is updated below using the accumulated dX.
				}
				for k := 0; k < inputSize; k++ {
					m.w1[row+k] -= learningRate * dZ[j] * m.inputValue(ctx, k)
				}
				m.b1[j] -= learningRate * dZ[j]
			}
			for slot, tokenID := range ctx {
				base := tokenID * m.cfg.EmbedDim
				for d := 0; d < m.cfg.EmbedDim; d++ {
					m.embeddings[base+d] -= learningRate * dX[slot*m.cfg.EmbedDim+d]
				}
			}
		}
		losses = append(losses, totalLoss/float64(len(ids)-1))
	}
	return losses, nil
}

func (m *Model) inputValue(context []int, index int) float64 {
	slot, dim := index/m.cfg.EmbedDim, index%m.cfg.EmbedDim
	tokenID := context[slot]
	return m.embeddings[tokenID*m.cfg.EmbedDim+dim]
}

func (m *Model) Next(context []int) ([]float64, error) {
	if len(context) == 0 {
		context = []int{2}
	}
	logits, _ := m.forward(context)
	return softmax(logits), nil
}

// Generate samples a continuation from the model. It is expected to be weak
// until trained on a sufficiently large and varied Spanish corpus.
func (m *Model) Generate(promptIDs []int, maxTokens int, temperature float64, seed int64) ([]int, error) {
	if maxTokens < 1 {
		return nil, errors.New("maxTokens debe ser mayor que cero")
	}
	if temperature <= 0 {
		return nil, errors.New("temperature debe ser mayor que cero")
	}
	rng := rand.New(rand.NewSource(seed))
	context := append([]int(nil), promptIDs...)
	generated := make([]int, 0, maxTokens)
	for step := 0; step < maxTokens; step++ {
		logits, _ := m.forward(context)
		maxLogit := math.Inf(-1)
		for _, v := range logits {
			if v > maxLogit {
				maxLogit = v
			}
		}
		probs := make([]float64, len(logits))
		total := 0.0
		for i, v := range logits {
			probs[i] = math.Exp((v - maxLogit) / temperature)
			// Never generate padding or BOS as ordinary text.
			if i == 0 || i == 2 {
				probs[i] = 0
			}
			total += probs[i]
		}
		if total == 0 {
			return generated, nil
		}
		pick := rng.Float64() * total
		chosen := 0
		for i, p := range probs {
			pick -= p
			if pick <= 0 {
				chosen = i
				break
			}
		}
		if chosen == 3 {
			break
		}
		generated = append(generated, chosen)
		context = append(context, chosen)
		if len(context) > m.cfg.Context {
			context = context[len(context)-m.cfg.Context:]
		}
	}
	return generated, nil
}
