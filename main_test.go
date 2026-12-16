package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestTokenizerRoundTrip(t *testing.T) {
	tokenizer := NewByteTokenizer()
	text := "Hola, mundo 🌎"
	tokens := tokenizer.Encode(text)
	if len(tokens) == 0 || tokenizer.Decode(tokens) != text {
		t.Fatalf("round-trip inválido: %v", tokens)
	}
	if tokenizer.VocabSize != 256 {
		t.Fatalf("vocabulario inesperado: %d", tokenizer.VocabSize)
	}
}

func TestEmbeddings(t *testing.T) {
	m := newModel(10, 7)
	vector := m.TextEmbedding("hola")
	if len(vector) != 10 {
		t.Fatalf("dimensión inesperada: %d", len(vector))
	}
	if score := cosineSimilarity(vector, vector); score < 0.999999 {
		t.Fatalf("un vector no es similar a sí mismo: %f", score)
	}
	if got := len(m.nearestTokens("hola", 3)); got != 3 {
		t.Fatalf("cantidad de vecinos inesperada: %d", got)
	}
}

func TestRotaryEmbeddingInverse(t *testing.T) {
	rope := NewRotaryEmbedding(10000)
	original := []float64{1, 2, 3, 4, 5, 6}
	rotated := append([]float64(nil), original...)
	rope.Apply(rotated, 37)
	rope.ApplyInverse(rotated, 37)
	for i := range original {
		if diff := rotated[i] - original[i]; diff > 1e-9 || diff < -1e-9 {
			t.Fatalf("RoPE no es reversible en %d: %v != %v", i, rotated[i], original[i])
		}
	}
}

func TestMaskedSelfAttentionCausalAndCache(t *testing.T) {
	attention := NewMaskedSelfAttention(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}, 9)
	for i := range attention.WQ {
		attention.WQ[i] = 0
		attention.WK[i] = 0
		attention.WV[i] = 0
		attention.WO[i] = 0
	}
	for i := 0; i < 4; i++ {
		attention.WQ[i*4+i] = 1
		attention.WK[i*4+i] = 1
		attention.WV[i*4+i] = 1
		attention.WO[i*4+i] = 1
	}
	sequence := [][]float64{{1, 0, 0, 0}, {0, 2, 0, 0}, {0, 0, 3, 0}}
	full := attention.Forward(sequence)
	prefix := attention.Forward(sequence[:1])
	for i := range full[0] {
		if diff := full[0][i] - prefix[0][i]; diff > 1e-9 || diff < -1e-9 {
			t.Fatalf("se atendió el futuro en dimensión %d", i)
		}
	}
	cache := attention.NewCache()
	incremental := make([][]float64, len(sequence))
	for i, input := range sequence {
		incremental[i] = attention.Append(cache, input, i)
	}
	for position := range full {
		for i := range full[position] {
			if diff := full[position][i] - incremental[position][i]; diff > 1e-9 || diff < -1e-9 {
				t.Fatalf("cache difiere en posición %d dimensión %d", position, i)
			}
		}
	}
	if len(cache.Keys) != 1 || len(cache.Keys[0]) != 3 {
		t.Fatalf("KV cache GQA inesperado: %#v", cache.Keys)
	}
}

func TestRMSNormAndResidual(t *testing.T) {
	norm := NewRMSNorm(3, 1e-6)
	input := []float64{3, 4, 0}
	output := norm.Apply(input)
	if output[0] < 1.03 || output[0] > 1.05 || output[1] < 1.37 || output[1] > 1.40 {
		t.Fatalf("RMSNorm inesperado: %v", output)
	}
	attention := NewMaskedSelfAttention(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1}, 2)
	for i := range attention.WQ {
		attention.WQ[i] = 0
		attention.WK[i] = 0
		attention.WV[i] = 0
		attention.WO[i] = 0
	}
	inputVector := []float64{1, -2, 3, -4}
	out := attention.Forward([][]float64{inputVector})[0]
	for i := range inputVector {
		if out[i] != inputVector[i] {
			t.Fatalf("residual no preserva la entrada: %v", out)
		}
	}
}

func TestSwiGLUIsTokenIndependent(t *testing.T) {
	ffn := NewSwiGLU(4, 12, 5)
	a := []float64{1, 2, 3, 4}
	b := []float64{-1, 0, 2, 1}
	outputs := ffn.Apply(a)
	outputsB := ffn.Apply(b)
	if len(outputs) != 4 || len(outputsB) != 4 {
		t.Fatal("dimensión FFN inválida")
	}
	// Cambiar otro token no puede cambiar la salida de a.
	again := ffn.Apply(a)
	for i := range outputs {
		if outputs[i] != again[i] {
			t.Fatal("la FFN mezcló tokens")
		}
	}
}

func TestTransformerBlockCache(t *testing.T) {
	config := AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}
	block := NewTransformerBlock(config, 12, 13)
	sequence := [][]float64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}
	full := block.Forward(sequence)
	cache := block.Attention.NewCache()
	incremental := make([][]float64, len(sequence))
	for i, input := range sequence {
		incremental[i] = block.Append(cache, input, i)
	}
	for position := range full {
		for i := range full[position] {
			if diff := full[position][i] - incremental[position][i]; diff > 1e-9 || diff < -1e-9 {
				t.Fatalf("bloque y cache difieren en %d/%d", position, i)
			}
		}
	}
}

func TestTransformerStackCache(t *testing.T) {
	config := AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}
	stack, err := NewTransformerStack(3, config, 12, 21)
	if err != nil {
		t.Fatal(err)
	}
	sequence := [][]float64{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}
	full := stack.Forward(sequence)
	cache := stack.NewCache()
	incremental := make([][]float64, len(sequence))
	for i, input := range sequence {
		incremental[i] = stack.Append(cache, input, i)
	}
	if len(cache.Layers) != 3 {
		t.Fatalf("capas en cache inesperadas: %d", len(cache.Layers))
	}
	for position := range full {
		for i := range full[position] {
			if diff := full[position][i] - incremental[position][i]; diff > 1e-9 || diff < -1e-9 {
				t.Fatalf("stack y cache difieren en %d/%d", position, i)
			}
		}
	}
}

func TestTransformerStackValidation(t *testing.T) {
	if _, err := NewTransformerStack(0, AttentionConfig{Dim: 4, Heads: 2}, 8, 1); err == nil {
		t.Fatal("debió rechazar cero capas")
	}
}

func TestTransformerLM(t *testing.T) {
	lm, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}, 2, 12, 31)
	if err != nil {
		t.Fatal(err)
	}
	tokens := lm.Tokenizer.Encode("hola")
	states := lm.Forward(tokens)
	if len(states) != len(tokens) || len(states[0]) != 4 {
		t.Fatalf("salida LM inesperada: %dx%d", len(states), len(states[0]))
	}
	generated := lm.Generate("hola", 5, 0.8, 7)
	if len([]byte(generated)) != len(tokens)+5 {
		t.Fatalf("longitud generada inesperada: %d", len([]byte(generated)))
	}
}

func TestTransformerLMTrainingAndPersistence(t *testing.T) {
	lm, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}, 1, 8, 41)
	if err != nil {
		t.Fatal(err)
	}
	data := []byte("abcabcabcabcabcabcabcabc")
	before := lm.Evaluate(data, 8)
	lm.TrainFull(data, 12, 8, 0.003, 3)
	after := lm.Evaluate(data, 8)
	if after >= before {
		t.Fatalf("el entrenamiento no redujo loss: antes=%v después=%v", before, after)
	}
	path := t.TempDir() + "/transformer.gob"
	if err := SaveTransformerLM(path, lm); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadTransformerLM(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := loaded.Generate("ab", 3, 0.8, 5); len(got) != 5 {
		t.Fatalf("generación cargada inesperada: %q", got)
	}
}

func TestFullBackwardGradientQ(t *testing.T) {
	lm, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 2, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}, 1, 8, 51)
	if err != nil {
		t.Fatal(err)
	}
	data := []byte("abc")
	graph, loss := lm.fullLoss(lm.Tokenizer.Encode(string(data)))
	graph.backward(loss)
	parameter := &lm.Stack.Blocks[0].Attention.WQ[0]
	analytic := graph.params[parameter].grad
	original := *parameter
	epsilon := 1e-5
	*parameter = original + epsilon
	plusGraph, plusLoss := lm.fullLoss(lm.Tokenizer.Encode(string(data)))
	_ = plusGraph
	*parameter = original - epsilon
	minusGraph, minusLoss := lm.fullLoss(lm.Tokenizer.Encode(string(data)))
	_ = minusGraph
	*parameter = original
	numeric := (plusLoss.value - minusLoss.value) / (2 * epsilon)
	if math.Abs(analytic-numeric) > 2e-3 {
		t.Fatalf("gradiente Q incorrecto: analytic=%f numeric=%f", analytic, numeric)
	}
}

func TestLossAndGradientsFinite(t *testing.T) {
	m := newModel(12, 1)
	loss, g := m.lossAndGradients([]byte("hola mundo hola mundo"))
	if loss <= 0 || loss != loss {
		t.Fatalf("loss inválida: %v", loss)
	}
	for _, values := range [][]float64{g.Wx, g.Wh, g.B, g.Why, g.By} {
		for _, v := range values {
			if v != v || v > 1e10 || v < -1e10 {
				t.Fatalf("gradiente inválido: %v", v)
			}
		}
	}
}

func TestTrainingAndPersistence(t *testing.T) {
	m := newModel(16, 2)
	corpus := []byte("argentum aprende texto. argentum aprende texto. ")
	before, _ := m.lossAndGradients(corpus)
	train(corpus, m, 20, 24, 0.03, 3)
	after, _ := m.lossAndGradients(corpus)
	if after >= before {
		t.Fatalf("el entrenamiento no redujo la pérdida: antes=%v después=%v", before, after)
	}
	path := filepath.Join(t.TempDir(), "model.gob")
	if err := saveModel(path, m); err != nil {
		t.Fatal(err)
	}
	loaded, err := loadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Hidden != m.Hidden || len(loaded.Wh) != len(m.Wh) {
		t.Fatal("modelo cargado incompleto")
	}
	if got := sample(loaded, "ar", 12, 0.8, 4); len(got) != 14 {
		t.Fatalf("longitud generada inesperada: %d", len(got))
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
}
