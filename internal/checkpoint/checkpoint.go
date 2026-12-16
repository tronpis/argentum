// Package checkpoint stores the model and its vocabulary in one local file.
package checkpoint

import (
	"encoding/gob"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tronpis/argentum/internal/model"
	"github.com/tronpis/argentum/internal/tokenizer"
)

const FormatVersion = 1

type File struct {
	Version int
	Tokens  []string
	Model   model.State
}

func Save(path string, vocab *tokenizer.Vocabulary, neuralModel *model.Model) error {
	if path == "" {
		return fmt.Errorf("ruta de checkpoint vacía")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	encErr := gob.NewEncoder(f).Encode(File{Version: FormatVersion, Tokens: vocab.Tokens, Model: neuralModel.State()})
	closeErr := f.Close()
	if encErr != nil {
		_ = os.Remove(tmp)
		return encErr
	}
	if closeErr != nil {
		_ = os.Remove(tmp)
		return closeErr
	}
	if err := os.Rename(tmp, path); err != nil {
		// Windows does not replace an existing destination with Rename.
		if removeErr := os.Remove(path); removeErr != nil && !os.IsNotExist(removeErr) {
			_ = os.Remove(tmp)
			return fmt.Errorf("reemplazar checkpoint anterior: %w", removeErr)
		}
		if retryErr := os.Rename(tmp, path); retryErr != nil {
			_ = os.Remove(tmp)
			return fmt.Errorf("instalar checkpoint: %w", retryErr)
		}
	}
	return nil
}

func Load(path string) (*tokenizer.Vocabulary, *model.Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	var saved File
	if err := gob.NewDecoder(f).Decode(&saved); err != nil {
		return nil, nil, fmt.Errorf("no se pudo leer el checkpoint: %w", err)
	}
	if saved.Version != FormatVersion {
		return nil, nil, fmt.Errorf("versión de checkpoint no compatible: %d", saved.Version)
	}
	vocab := tokenizer.FromTokens(saved.Tokens)
	neuralModel, err := model.FromState(saved.Model)
	if err != nil {
		return nil, nil, err
	}
	if neuralModel.VocabSize() != vocab.Len() {
		return nil, nil, fmt.Errorf("el tamaño del vocabulario no coincide con el modelo")
	}
	return vocab, neuralModel, nil
}
