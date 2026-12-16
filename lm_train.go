package main

import (
	"encoding/gob"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
)

func (m *TransformerLM) lossAndEmbeddingGradients(data []byte) (float64, []float64) {
	tokens := m.Tokenizer.Encode(string(data))
	if len(tokens) < 2 {
		return 0, make([]float64, len(m.Embeddings))
	}
	states := m.Forward(tokens[:len(tokens)-1])
	grad := make([]float64, len(m.Embeddings))
	loss := 0.0
	for position, state := range states {
		logits := m.logits(state)
		maxLogit := math.Inf(-1)
		for _, value := range logits {
			if value > maxLogit {
				maxLogit = value
			}
		}
		probabilities := make([]float64, m.VocabSize)
		sum := 0.0
		for token, value := range logits {
			probabilities[token] = math.Exp(value - maxLogit)
			sum += probabilities[token]
		}
		for token := range probabilities {
			probabilities[token] /= sum
		}
		target := tokens[position+1]
		loss -= math.Log(math.Max(probabilities[target], 1e-12))
		probabilities[target]--
		for token, probability := range probabilities {
			for dimension, value := range state {
				grad[token*m.Dim+dimension] += probability * value
			}
		}
	}
	count := float64(len(states))
	for i := range grad {
		grad[i] /= count
	}
	return loss / count, grad
}

func clipAndAdam(parameter, first, second, gradient []float64, step int, rate, clip float64) {
	norm := 0.0
	for _, value := range gradient {
		norm += value * value
	}
	norm = math.Sqrt(norm)
	scale := 1.0
	if clip > 0 && norm > clip {
		scale = clip / norm
	}
	beta1, beta2, eps := 0.9, 0.999, 1e-8
	bias1 := 1 - math.Pow(beta1, float64(step))
	bias2 := 1 - math.Pow(beta2, float64(step))
	for i, raw := range gradient {
		value := raw * scale
		first[i] = beta1*first[i] + (1-beta1)*value
		second[i] = beta2*second[i] + (1-beta2)*value*value
		parameter[i] -= rate * (first[i] / bias1) / (math.Sqrt(second[i]/bias2) + eps)
	}
}

// Train ajusta los embeddings atados a la cabeza de salida con teacher forcing.
// El stack Transformer queda congelado en esta primera ruta de entrenamiento;
// la API separa claramente esta fase de un futuro backward completo del stack.
func (m *TransformerLM) Train(data []byte, steps, sequenceLength int, rate float64, seed int64) {
	if len(data) < 2 {
		panic("el corpus debe tener al menos dos tokens")
	}
	r := rand.New(rand.NewSource(seed))
	first := make([]float64, len(m.Embeddings))
	second := make([]float64, len(m.Embeddings))
	smooth := 0.0
	for step := 1; step <= steps; step++ {
		window := min(len(data), max(2, sequenceLength+1))
		start := r.Intn(max(1, len(data)-window+1))
		tokens := data[start:min(len(data), start+window)]
		loss, gradient := m.lossAndEmbeddingGradients(tokens)
		clipAndAdam(m.Embeddings, first, second, gradient, step, rate, 1)
		smooth = 0.99*smooth + 0.01*loss
		if step == 1 || step%100 == 0 || step == steps {
			fmt.Printf("step %d/%d loss %.4f smooth %.4f\n", step, steps, loss, smooth)
		}
	}
}

func (m *TransformerLM) Evaluate(data []byte, sequenceLength int) float64 {
	if len(data) < 2 {
		return 0
	}
	window := min(len(data), max(2, sequenceLength+1))
	total, count := 0.0, 0
	for start := 0; start+1 < len(data); start += window {
		end := min(len(data), start+window)
		if end-start < 2 {
			break
		}
		loss, _ := m.lossAndEmbeddingGradients(data[start:end])
		total += loss
		count++
	}
	if count == 0 {
		return 0
	}
	return total / float64(count)
}

func SaveTransformerLM(path string, model *TransformerLM) error {
	if path == "" {
		return fmt.Errorf("la ruta del checkpoint está vacía")
	}
	if err := model.Validate(); err != nil {
		return fmt.Errorf("no se puede guardar un Transformer inválido: %w", err)
	}

	// El temporal se crea junto al destino para que el rename ocurra en el
	// mismo filesystem. Un fallo de escritura no destruye el checkpoint previo.
	file, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tempPath := file.Name()
	defer os.Remove(tempPath)

	if err := gob.NewEncoder(file).Encode(model); err != nil {
		_ = file.Close()
		return fmt.Errorf("no se pudo codificar el checkpoint: %w", err)
	}
	if err := file.Sync(); err != nil {
		_ = file.Close()
		return fmt.Errorf("no se pudo sincronizar el checkpoint: %w", err)
	}
	if err := file.Close(); err != nil {
		return fmt.Errorf("no se pudo cerrar el checkpoint: %w", err)
	}
	if err := os.Rename(tempPath, path); err != nil {
		return fmt.Errorf("no se pudo reemplazar el checkpoint: %w", err)
	}
	return nil
}

func LoadTransformerLM(path string) (*TransformerLM, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	var model TransformerLM
	if err := gob.NewDecoder(file).Decode(&model); err != nil {
		return nil, fmt.Errorf("checkpoint Transformer inválido: %w", err)
	}
	if err := model.Validate(); err != nil {
		return nil, fmt.Errorf("checkpoint Transformer inconsistente: %w", err)
	}
	return &model, nil
}
