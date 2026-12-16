package main

import (
	"bytes"
	"fmt"
)

// BPETokenizer implements byte-level Byte Pair Encoding. IDs 0..255 are raw
// bytes; each learned merge appends one deterministic token to the vocabulary.
type BPETokenizer struct {
	Name string
	Vocab [][]byte
	Merges [][2]int
}

func NewBPETokenizer() *BPETokenizer {
	t := &BPETokenizer{Name: "argentum-bpe-v1", Vocab: make([][]byte, 256)}
	for i := 0; i < 256; i++ {
		t.Vocab[i] = []byte{byte(i)}
	}
	return t
}

func pairKey(a, b int) uint64 { return uint64(uint32(a))<<32 | uint64(uint32(b)) }

func TrainBPETokenizer(text string, targetVocab int) *BPETokenizer {
	t := NewBPETokenizer()
	if targetVocab < 256 {
		targetVocab = 256
	}
	raw := []byte(text)
	ids := make([]int, len(raw))
	for i, b := range raw {
		ids[i] = int(b)
	}
	for len(t.Vocab) < targetVocab {
		counts := make(map[uint64]int)
		for i := 0; i+1 < len(ids); i++ {
			counts[pairKey(ids[i], ids[i+1])]++
		}
		var best uint64
		bestCount := 1
		for pair, count := range counts {
			if count > bestCount || (count == bestCount && pair < best) {
				best, bestCount = pair, count
			}
		}
		if bestCount < 2 {
			break
		}
		left, right := int(uint32(best>>32)), int(uint32(best))
		merged := append(append([]byte(nil), t.Vocab[left]...), t.Vocab[right]...)
		newID := len(t.Vocab)
		t.Vocab = append(t.Vocab, merged)
		t.Merges = append(t.Merges, [2]int{left, right})
		next := make([]int, 0, len(ids))
		for i := 0; i < len(ids); {
			if i+1 < len(ids) && ids[i] == left && ids[i+1] == right {
				next = append(next, newID)
				i += 2
			} else {
				next = append(next, ids[i])
				i++
			}
		}
		ids = next
	}
	return t
}

func (t *BPETokenizer) Encode(text string) []int {
	if t == nil || len(t.Vocab) < 256 {
		t = NewBPETokenizer()
	}
	raw := []byte(text)
	ids := make([]int, len(raw))
	for i, b := range raw {
		ids[i] = int(b)
	}
	for mergeIndex, merge := range t.Merges {
		next := make([]int, 0, len(ids))
		for i := 0; i < len(ids); {
			if i+1 < len(ids) && ids[i] == merge[0] && ids[i+1] == merge[1] {
				next = append(next, 256+mergeIndex)
				i += 2
			} else {
				next = append(next, ids[i])
				i++
			}
		}
		ids = next
	}
	return ids
}

func (t *BPETokenizer) Decode(ids []int) string {
	var out bytes.Buffer
	for _, id := range ids {
		if id >= 0 && id < len(t.Vocab) {
			out.Write(t.Vocab[id])
		}
	}
	return out.String()
}

func (t *BPETokenizer) TokenStrings(ids []int) []string {
	out := make([]string, len(ids))
	for i, id := range ids {
		if id >= 0 && id < len(t.Vocab) {
			out[i] = fmt.Sprintf("%d:%q", id, string(t.Vocab[id]))
		} else {
			out[i] = "<invalid>"
		}
	}
	return out
}

func (t *BPETokenizer) String() string {
	if t == nil {
		return "argentum-bpe-v1 (sin vocabulario)"
	}
	return fmt.Sprintf("%s (vocabulario=%d, merges=%d)", t.Name, len(t.Vocab), len(t.Merges))
}

func (t *BPETokenizer) Validate() error {
	if t == nil || len(t.Vocab) < 256 || len(t.Vocab) != 256+len(t.Merges) {
		return fmt.Errorf("vocabulario BPE inconsistente")
	}
	for i := 0; i < 256; i++ {
		if len(t.Vocab[i]) != 1 || t.Vocab[i][0] != byte(i) {
			return fmt.Errorf("token base BPE %d no representa su byte original", i)
		}
	}
	for i, merge := range t.Merges {
		if merge[0] < 0 || merge[1] < 0 || merge[0] >= 256+i || merge[1] >= 256+i {
			return fmt.Errorf("merge %d referencia un token inexistente", i)
		}
		expected := make([]byte, 0, len(t.Vocab[merge[0]])+len(t.Vocab[merge[1]]))
		expected = append(expected, t.Vocab[merge[0]]...)
		expected = append(expected, t.Vocab[merge[1]]...)
		if !bytes.Equal(t.Vocab[256+i], expected) {
			return fmt.Errorf("el token %d no coincide con su regla BPE", 256+i)
		}
	}
	return nil
}
