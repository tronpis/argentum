package tokenizer

import "testing"

func TestEncodePromptAndCorpusBoundaries(t *testing.T) {
	v := Build("hola mundo hola")
	prompt := v.Encode("hola mundo")
	if len(prompt) != 3 || prompt[0] != BOSID {
		t.Fatalf("prompt inesperado: %v", prompt)
	}
	if prompt[len(prompt)-1] == EOSID {
		t.Fatalf("el prompt no debe terminar en EOS: %v", prompt)
	}
	corpus := v.EncodeCorpus("hola mundo")
	if corpus[0] != BOSID || corpus[len(corpus)-1] != EOSID {
		t.Fatalf("límites de corpus incorrectos: %v", corpus)
	}
}
