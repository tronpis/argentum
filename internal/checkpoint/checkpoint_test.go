package checkpoint

import (
	"path/filepath"
	"reflect"
	"testing"

	"github.com/tronpis/argentum/internal/model"
	"github.com/tronpis/argentum/internal/tokenizer"
)

func TestSaveLoadRoundTrip(t *testing.T) {
	vocab := tokenizer.Build("hola mundo hola Go")
	m, err := model.New(vocab.Len(), model.Config{Context: 2, EmbedDim: 4, Hidden: 8}, 11)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.gob")
	if err := Save(path, vocab, m); err != nil {
		t.Fatal(err)
	}
	loadedVocab, loadedModel, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(vocab.Tokens, loadedVocab.Tokens) {
		t.Fatal("el vocabulario cambió al cargar")
	}
	if !reflect.DeepEqual(m.State(), loadedModel.State()) {
		t.Fatal("los pesos cambiaron al cargar")
	}
}
