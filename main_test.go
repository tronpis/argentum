package main

import (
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
