package main

import "fmt"

// Tokenizer convierte texto UTF-8 a tokens de byte. El byte-level tokenizer usa
// el vocabulario completo 0..255, por lo que nunca necesita un token desconocido
// y puede reconstruir exactamente cualquier entrada UTF-8.
type Tokenizer struct {
	Name      string
	VocabSize int
}

func NewByteTokenizer() Tokenizer {
	return Tokenizer{Name: "argentum-byte-v1", VocabSize: 256}
}

func (t Tokenizer) Encode(text string) []byte {
	return []byte(text)
}

func (t Tokenizer) Decode(tokens []byte) string {
	return string(tokens)
}

func (t Tokenizer) TokenStrings(tokens []byte) []string {
	result := make([]string, len(tokens))
	for i, token := range tokens {
		result[i] = fmt.Sprintf("%d(0x%02x)", token, token)
	}
	return result
}

func (t Tokenizer) String() string {
	return fmt.Sprintf("%s (vocabulario=%d)", t.Name, t.VocabSize)
}
