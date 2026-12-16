// Argentum es un modelo de lenguaje autoregresivo pequeño y educativo escrito
// únicamente con la biblioteca estándar de Go. Usa un RNN tanh a nivel de byte
// para que pueda entrenarse y ejecutarse sin Python, CUDA ni dependencias externas.
package main

import (
	"encoding/gob"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"time"
)

const vocabSize = 256

type Model struct {
	Hidden     int
	Tokenizer  Tokenizer
	RoPE       RotaryEmbedding
	Embeddings []float64 // token -> vector
	Wh         []float64 // hidden -> hidden
	B          []float64
	Why        []float64 // hidden -> vocab
	By         []float64
}

type gradients struct {
	Wx, Wh, B, Why, By []float64
}

func newModel(hidden int, seed int64) *Model {
	r := rand.New(rand.NewSource(seed))
	m := &Model{Hidden: hidden, Tokenizer: NewByteTokenizer(), RoPE: NewRotaryEmbedding(10000), Embeddings: make([]float64, vocabSize*hidden), Wh: make([]float64, hidden*hidden), B: make([]float64, hidden), Why: make([]float64, hidden*vocabSize), By: make([]float64, vocabSize)}
	// Xavier-like initialization keeps the first recurrent steps stable.
	stdIn := 1.0 / math.Sqrt(float64(hidden))
	for i := range m.Embeddings {
		m.Embeddings[i] = (r.Float64()*2 - 1) * stdIn
	}
	for i := range m.Wh {
		m.Wh[i] = (r.Float64()*2 - 1) * stdIn
	}
	for i := range m.Why {
		m.Why[i] = (r.Float64()*2 - 1) * stdIn
	}
	return m
}

func newGradients(hidden int) *gradients {
	return &gradients{make([]float64, vocabSize*hidden), make([]float64, hidden*hidden), make([]float64, hidden), make([]float64, hidden*vocabSize), make([]float64, vocabSize)}
}

func (g *gradients) zero() {
	for _, a := range [][]float64{g.Wx, g.Wh, g.B, g.Why, g.By} {
		for i := range a {
			a[i] = 0
		}
	}
}

// lossAndGradients hace forward y BPTT sobre una secuencia de bytes. El objetivo
// de cada posición es el byte siguiente, como en un language model causal.
func (m *Model) lossAndGradients(input []byte) (float64, *gradients) {
	if len(input) < 2 {
		return 0, newGradients(m.Hidden)
	}
	t := len(input) - 1
	h := make([][]float64, t+1)
	for i := range h {
		h[i] = make([]float64, m.Hidden)
	}
	probs := make([][]float64, t)
	loss := 0.0
	for step := 0; step < t; step++ {
		x := int(input[step])
		for j := 0; j < m.Hidden; j++ {
			v := m.B[j] + m.Embeddings[x*m.Hidden+j]
			for k := 0; k < m.Hidden; k++ {
				v += m.Wh[k*m.Hidden+j] * h[step][k]
			}
			h[step+1][j] = math.Tanh(v)
		}
		m.RoPE.Apply(h[step+1], step)
		logits := make([]float64, vocabSize)
		maxLogit := math.Inf(-1)
		for c := 0; c < vocabSize; c++ {
			v := m.By[c]
			for j := 0; j < m.Hidden; j++ {
				v += h[step+1][j] * m.Why[j*vocabSize+c]
			}
			logits[c] = v
			if v > maxLogit {
				maxLogit = v
			}
		}
		p := make([]float64, vocabSize)
		sum := 0.0
		for c := range p {
			p[c] = math.Exp(logits[c] - maxLogit)
			sum += p[c]
		}
		for c := range p {
			p[c] /= sum
		}
		target := int(input[step+1])
		loss -= math.Log(math.Max(p[target], 1e-12))
		probs[step] = p
	}
	g := newGradients(m.Hidden)
	dhNext := make([]float64, m.Hidden)
	for step := t - 1; step >= 0; step-- {
		dlogits := make([]float64, vocabSize)
		copy(dlogits, probs[step])
		dlogits[int(input[step+1])]--
		for c := 0; c < vocabSize; c++ {
			g.By[c] += dlogits[c]
		}
		for j := 0; j < m.Hidden; j++ {
			for c := 0; c < vocabSize; c++ {
				g.Why[j*vocabSize+c] += h[step+1][j] * dlogits[c]
			}
		}
		dh := make([]float64, m.Hidden)
		copy(dh, dhNext)
		for j := 0; j < m.Hidden; j++ {
			for c := 0; c < vocabSize; c++ {
				dh[j] += m.Why[j*vocabSize+c] * dlogits[c]
			}
		}
		m.RoPE.ApplyInverse(dh, step)
		dpre := make([]float64, m.Hidden)
		for j := 0; j < m.Hidden; j++ {
			dpre[j] = dh[j] * (1 - h[step+1][j]*h[step+1][j])
			g.B[j] += dpre[j]
			g.Wx[int(input[step])*m.Hidden+j] += dpre[j]
		}
		for k := 0; k < m.Hidden; k++ {
			for j := 0; j < m.Hidden; j++ {
				g.Wh[k*m.Hidden+j] += h[step][k] * dpre[j]
			}
		}
		for k := 0; k < m.Hidden; k++ {
			dhNext[k] = 0
			for j := 0; j < m.Hidden; j++ {
				dhNext[k] += m.Wh[k*m.Hidden+j] * dpre[j]
			}
		}
	}
	return loss / float64(t), g
}

// adam es el optimizador Adam, con clipping por norma global. El estado vive
// fuera del modelo para que los archivos gob sigan conteniendo solo los pesos.
type adam struct {
	m, v *gradients
	step int
}

func newAdam(hidden int) *adam { return &adam{m: newGradients(hidden), v: newGradients(hidden)} }

func (a *adam) apply(m *Model, g *gradients, rate, clip float64) {
	all := [][]float64{g.Wx, g.Wh, g.B, g.Why, g.By}
	params := [][]float64{m.Embeddings, m.Wh, m.B, m.Why, m.By}
	first := [][]float64{a.m.Wx, a.m.Wh, a.m.B, a.m.Why, a.m.By}
	second := [][]float64{a.v.Wx, a.v.Wh, a.v.B, a.v.Why, a.v.By}
	norm := 0.0
	for _, grad := range all {
		for _, value := range grad {
			norm += value * value
		}
	}
	norm = math.Sqrt(norm)
	scale := 1.0
	if clip > 0 && norm > clip {
		scale = clip / norm
	}
	a.step++
	beta1, beta2, eps := 0.9, 0.999, 1e-8
	bias1 := 1 - math.Pow(beta1, float64(a.step))
	bias2 := 1 - math.Pow(beta2, float64(a.step))
	for n, grad := range all {
		for i, raw := range grad {
			value := raw * scale
			first[n][i] = beta1*first[n][i] + (1-beta1)*value
			second[n][i] = beta2*second[n][i] + (1-beta2)*value*value
			mh := first[n][i] / bias1
			vh := second[n][i] / bias2
			params[n][i] -= rate * mh / (math.Sqrt(vh) + eps)
		}
	}
}

func sample(m *Model, prompt string, length int, temperature float64, seed int64) string {
	if temperature <= 0 {
		temperature = 1
	}
	r := rand.New(rand.NewSource(seed))
	out := m.Tokenizer.Encode(prompt)
	state := make([]float64, m.Hidden)
	for position, token := range out {
		state = m.step(state, token, position)
	}
	for i := 0; i < length; i++ {
		logits := make([]float64, vocabSize)
		max := math.Inf(-1)
		for c := range logits {
			v := m.By[c]
			for j := 0; j < m.Hidden; j++ {
				v += state[j] * m.Why[j*vocabSize+c]
			}
			logits[c] = v / temperature
			if logits[c] > max {
				max = logits[c]
			}
		}
		probs := make([]float64, vocabSize)
		sum := 0.0
		for c := range probs {
			probs[c] = math.Exp(logits[c] - max)
			sum += probs[c]
		}
		q := r.Float64() * sum
		next := 0
		for c, p := range probs {
			q -= p
			if q <= 0 {
				next = c
				break
			}
		}
		out = append(out, byte(next))
		state = m.step(state, byte(next), len(out)-1)
	}
	return m.Tokenizer.Decode(out)
}

func (m *Model) step(prev []float64, token byte, position int) []float64 {
	next := make([]float64, m.Hidden)
	x := int(token)
	for j := range next {
		v := m.B[j] + m.Embeddings[x*m.Hidden+j]
		for k := 0; k < m.Hidden; k++ {
			v += prev[k] * m.Wh[k*m.Hidden+j]
		}
		next[j] = math.Tanh(v)
	}
	m.RoPE.Apply(next, position)
	return next
}

func saveModel(path string, m *Model) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return gob.NewEncoder(f).Encode(m)
}
func loadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var m Model
	err = gob.NewDecoder(f).Decode(&m)
	return &m, err
}

func train(data []byte, m *Model, steps, seq int, rate float64, seed int64) {
	if len(data) < 2 {
		panic("el corpuso debe tener al menos dos bytes")
	}
	r := rand.New(rand.NewSource(seed))
	optim := newAdam(m.Hidden)
	avg := 0.0
	for step := 1; step <= steps; step++ {
		start := r.Intn(max(1, len(data)-seq))
		end := min(len(data), start+seq)
		loss, g := m.lossAndGradients(data[start:end])
		optim.apply(m, g, rate, 5)
		avg = 0.99*avg + 0.01*loss
		if step == 1 || step%100 == 0 || step == steps {
			fmt.Printf("step %d/%d  loss %.4f  smooth %.4f\n", step, steps, loss, avg)
		}
	}
}

func evaluate(data []byte, m *Model, seq int) float64 {
	if len(data) < 2 {
		return 0
	}
	window := min(len(data), max(2, seq))
	total, count := 0.0, 0
	for start := 0; start+1 < len(data); start += window {
		end := min(len(data), start+window)
		if end-start < 2 {
			break
		}
		loss, _ := m.lossAndGradients(data[start:end])
		total += loss
		count++
	}
	if count == 0 {
		return 0
	}
	return total / float64(count)
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func main() {
	if len(os.Args) < 2 {
		usage()
		return
	}
	switch os.Args[1] {
	case "train":
		fs := flag.NewFlagSet("train", flag.ExitOnError)
		dataPath := fs.String("data", "", "archivo de texto para entrenar")
		modelPath := fs.String("model", "argentum.gob", "archivo de salida")
		hidden := fs.Int("hidden", 128, "tamaño del estado oculto")
		steps := fs.Int("steps", 2000, "pasos de entrenamiento")
		seq := fs.Int("seq", 64, "longitud de contexto")
		rate := fs.Float64("lr", 0.05, "tasa de aprendizaje")
		seed := fs.Int64("seed", 42, "semilla reproducible para modelo y entrenamiento")
		ropeBase := fs.Float64("rope-base", 10000, "base de frecuencias de Rotary Position Embeddings")
		fs.Parse(os.Args[2:])
		if *dataPath == "" {
			fmt.Fprintln(os.Stderr, "falta -data")
			os.Exit(2)
		}
		data, err := os.ReadFile(*dataPath)
		if err != nil {
			panic(err)
		}
		tokenizer := NewByteTokenizer()
		tokens := tokenizer.Encode(string(data))
		m := newModel(*hidden, *seed)
		m.RoPE = NewRotaryEmbedding(*ropeBase)
		cut := len(data) * 9 / 10
		if cut < 2 {
			cut = len(data)
		}
		train(tokens[:cut], m, *steps, *seq, *rate, *seed+1)
		if cut < len(tokens) {
			fmt.Printf("validation loss %.4f\n", evaluate(tokens[cut:], m, *seq))
		}
		if err := saveModel(*modelPath, m); err != nil {
			panic(err)
		}
		fmt.Printf("modelo guardado en %s\n", *modelPath)
	case "tokenize":
		fs := flag.NewFlagSet("tokenize", flag.ExitOnError)
		text := fs.String("text", "", "texto que se quiere inspeccionar")
		fs.Parse(os.Args[2:])
		tokenizer := NewByteTokenizer()
		tokens := tokenizer.Encode(*text)
		fmt.Printf("tokenizer: %s\nids: %v\ntokens: %v\ndecoded: %q\n", tokenizer, tokens, tokenizer.TokenStrings(tokens), tokenizer.Decode(tokens))
	case "embed":
		fs := flag.NewFlagSet("embed", flag.ExitOnError)
		modelPath := fs.String("model", "argentum.gob", "modelo entrenado")
		text := fs.String("text", "", "texto a convertir en embedding")
		nearest := fs.Int("nearest", 5, "cantidad de tokens similares a mostrar")
		fs.Parse(os.Args[2:])
		m, err := loadModel(*modelPath)
		if err != nil {
			panic(err)
		}
		vector := m.TextEmbedding(*text)
		fmt.Printf("dimension: %d\nembedding: %v\n", len(vector), vector)
		for _, item := range m.nearestTokens(*text, *nearest) {
			fmt.Printf("token=%d score=%.6f\n", item.Token, item.Score)
		}
	case "chat":
		runAgentChat(os.Args[2:])
	case "agent":
		runAgentCLI(os.Args[2:])
	case "train-transformer":
		fs := flag.NewFlagSet("train-transformer", flag.ExitOnError)
		dataPath := fs.String("data", "", "archivo de texto para entrenar")
		modelPath := fs.String("model", "transformer.gob", "archivo de salida")
		dim := fs.Int("dim", 64, "dimensión del modelo")
		heads := fs.Int("heads", 4, "cantidad de cabezas de consulta")
		kvHeads := fs.Int("kv-heads", 2, "cantidad de cabezas K/V para GQA")
		layers := fs.Int("layers", 2, "capas Transformer")
		intermediate := fs.Int("intermediate", 256, "dimensión intermedia de SwiGLU")
		steps := fs.Int("steps", 1000, "pasos de entrenamiento")
		seq := fs.Int("seq", 64, "longitud de contexto")
		rate := fs.Float64("lr", 0.001, "tasa de aprendizaje")
		seed := fs.Int64("seed", 42, "semilla reproducible")
		bpeVocab := fs.Int("bpe-vocab", 512, "tamaño objetivo del vocabulario BPE (mínimo 256)")
		fs.Parse(os.Args[2:])
		if *dataPath == "" {
			fmt.Fprintln(os.Stderr, "falta -data")
			os.Exit(2)
		}
		data, err := os.ReadFile(*dataPath)
		if err != nil {
			panic(err)
		}
		cut := len(data) * 9 / 10
		if cut < 2 {
			cut = len(data)
		}
		tokenizer := TrainBPETokenizer(string(data[:cut]), *bpeVocab)
		fmt.Println("tokenizador:", tokenizer)
		config := AttentionConfig{Dim: *dim, Heads: *heads, KVHeads: *kvHeads, RoPE: NewRotaryEmbedding(10000)}
		lm, err := NewTransformerLMWithTokenizer(config, *layers, *intermediate, *seed, tokenizer)
		if err != nil {
			panic(err)
		}
		lm.TrainFull(data[:cut], *steps, *seq, *rate, *seed+1)
		if cut < len(data) {
			fmt.Printf("validation loss %.4f\n", lm.Evaluate(data[cut:], *seq))
		}
		if err := SaveTransformerLM(*modelPath, lm); err != nil {
			panic(err)
		}
		fmt.Printf("transformer guardado en %s\n", *modelPath)
	case "generate-transformer":
		fs := flag.NewFlagSet("generate-transformer", flag.ExitOnError)
		modelPath := fs.String("model", "transformer.gob", "modelo Transformer")
		prompt := fs.String("prompt", "", "texto inicial")
		length := fs.Int("length", 200, "bytes a generar")
		temperature := fs.Float64("temperature", 0.8, "temperatura")
		seed := fs.Int64("seed", 42, "semilla")
		fs.Parse(os.Args[2:])
		lm, err := LoadTransformerLM(*modelPath)
		if err != nil {
			panic(err)
		}
		fmt.Print(lm.Generate(*prompt, *length, *temperature, *seed))
	case "generate":
		fs := flag.NewFlagSet("generate", flag.ExitOnError)
		modelPath := fs.String("model", "argentum.gob", "modelo")
		prompt := fs.String("prompt", "", "texto inicial")
		length := fs.Int("length", 200, "bytes a generar")
		temp := fs.Float64("temperature", 0.8, "temperatura")
		seed := fs.Int64("seed", time.Now().UnixNano(), "semilla")
		fs.Parse(os.Args[2:])
		m, err := loadModel(*modelPath)
		if err != nil {
			panic(err)
		}
		fmt.Print(sample(m, *prompt, *length, *temp, *seed))
	default:
		usage()
	}
}
func usage() {
	fmt.Println(`Argentum - modelo de lenguaje autoregresivo en Go

Entrenar:
  go run . train -data corpus.txt -model argentum.gob -steps 5000

Generar:
  go run . generate -model argentum.gob -prompt "Érase una vez " -length 300

Tokenizar:
  go run . tokenize -text "Hola, mundo 🌎"

Embeddings:
  go run . embed -model argentum.gob -text "Hola mundo" -nearest 5

Conversar con el agente IA-GO:
  go run . chat -model transformer.gob

Modo experimental de agente con herramientas:
  go run . agent -model transformer.gob -prompt "¿Cuánto es (12 + 8) * 3?"

Entrenar Transformer:
  go run . train-transformer -data corpus.txt -model transformer.gob -steps 1000

Generar con Transformer:
  go run . generate-transformer -model transformer.gob -prompt "Hola " -length 100

El modelo trabaja a nivel de byte y está pensado para aprendizaje, prototipos y
entornos sin dependencias. Para mejores resultados, usa un corpus de texto amplio.`)
}
