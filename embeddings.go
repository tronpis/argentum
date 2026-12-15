package main

import (
	"math"
	"sort"
)

// TokenEmbedding devuelve una copia del vector aprendible de un token.
func (m *Model) TokenEmbedding(token byte) []float64 {
	vector := make([]float64, m.Hidden)
	start := int(token) * m.Hidden
	copy(vector, m.Embeddings[start:start+m.Hidden])
	return vector
}

// TextEmbedding hace mean pooling de los embeddings de sus tokens. Es una
// representación compacta y útil para comparar textos sin añadir otra red.
func (m *Model) TextEmbedding(text string) []float64 {
	tokens := m.Tokenizer.Encode(text)
	vector := make([]float64, m.Hidden)
	if len(tokens) == 0 {
		return vector
	}
	for _, token := range tokens {
		start := int(token) * m.Hidden
		for i := 0; i < m.Hidden; i++ {
			vector[i] += m.Embeddings[start+i]
		}
	}
	for i := range vector {
		vector[i] /= float64(len(tokens))
	}
	return vector
}

func cosineSimilarity(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	dot, na, nb := 0.0, 0.0, 0.0
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

type tokenSimilarity struct {
	Token byte
	Score float64
}

func (m *Model) nearestTokens(text string, limit int) []tokenSimilarity {
	if limit < 1 {
		return nil
	}
	target := m.TextEmbedding(text)
	items := make([]tokenSimilarity, vocabSize)
	for token := 0; token < vocabSize; token++ {
		items[token] = tokenSimilarity{Token: byte(token), Score: cosineSimilarity(target, m.TokenEmbedding(byte(token)))}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Score > items[j].Score })
	if limit > len(items) {
		limit = len(items)
	}
	return items[:limit]
}
