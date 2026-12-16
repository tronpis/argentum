// Package tokenizer implements IA-GO's first, deliberately simple word tokenizer.
// It uses only the Go standard library. The vocabulary is learned from the corpus.
package tokenizer

import (
	"sort"
	"strings"
)

const (
	PadToken = "<pad>"
	UNKToken = "<unk>"
	BOSToken = "<bos>"
	EOSToken = "<eos>"
)

const (
	PadID = 0
	UNKID = 1
	BOSID = 2
	EOSID = 3
)

type Vocabulary struct {
	Tokens []string
	index  map[string]int
}

func Build(text string) *Vocabulary {
	seen := make(map[string]struct{})
	for _, token := range strings.Fields(text) {
		seen[token] = struct{}{}
	}
	words := make([]string, 0, len(seen))
	for token := range seen {
		if token != PadToken && token != UNKToken && token != BOSToken && token != EOSToken {
			words = append(words, token)
		}
	}
	sort.Strings(words)
	tokens := []string{PadToken, UNKToken, BOSToken, EOSToken}
	tokens = append(tokens, words...)
	return FromTokens(tokens)
}

func FromTokens(tokens []string) *Vocabulary {
	copyTokens := append([]string(nil), tokens...)
	v := &Vocabulary{Tokens: copyTokens, index: make(map[string]int, len(copyTokens))}
	for i, token := range copyTokens {
		v.index[token] = i
	}
	return v
}

func (v *Vocabulary) Len() int { return len(v.Tokens) }

func (v *Vocabulary) Encode(text string) []int {
	words := strings.Fields(text)
	ids := make([]int, 0, len(words)+2)
	ids = append(ids, BOSID)
	for _, word := range words {
		id, ok := v.index[word]
		if !ok {
			id = UNKID
		}
		ids = append(ids, id)
	}
	return ids
}

func (v *Vocabulary) Decode(ids []int) string {
	words := make([]string, 0, len(ids))
	for _, id := range ids {
		if id < 0 || id >= len(v.Tokens) || id == PadID || id == BOSID || id == EOSID {
			continue
		}
		if id == UNKID {
			words = append(words, "[desconocido]")
			continue
		}
		words = append(words, v.Tokens[id])
	}
	return strings.Join(words, " ")
}

// EncodeCorpus joins documents with explicit BOS/EOS boundaries so the model
// learns where one training example ends and another begins.
func (v *Vocabulary) EncodeCorpus(text string) []int {
	ids := []int{BOSID}
	for _, word := range strings.Fields(text) {
		id, ok := v.index[word]
		if !ok {
			id = UNKID
		}
		ids = append(ids, id)
	}
	ids = append(ids, EOSID)
	return ids
}
