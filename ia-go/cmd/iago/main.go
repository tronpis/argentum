package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"ia-go/internal/agent"
	"ia-go/internal/checkpoint"
	"ia-go/internal/model"
	"ia-go/internal/tokenizer"
	"ia-go/internal/tools"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "train":
		err = train(os.Args[2:])
	case "chat":
		err = chat(os.Args[2:])
	case "help", "-h", "--help":
		usage()
	default:
		usage()
		err = fmt.Errorf("comando desconocido: %s", os.Args[1])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Println(`IA-GO — IA experimental escrita íntegramente en Go

Comandos:
  train   Entrena un modelo nuevo desde un corpus de texto
  chat    Conversa con un checkpoint entrenado

Ejemplos:
  go run ./cmd/iago train -data data/es_demo.txt -out models/iago.gob -epochs 80
  go run ./cmd/iago chat -model models/iago.gob`)
}

func train(args []string) error {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	dataPath := fs.String("data", "data/es_demo.txt", "archivo de entrenamiento en español")
	outPath := fs.String("out", "models/iago.gob", "ruta del checkpoint de salida")
	epochs := fs.Int("epochs", 80, "cantidad de épocas")
	contextSize := fs.Int("context", 4, "cantidad de tokens de contexto")
	embed := fs.Int("embed", 16, "dimensión de embeddings")
	hidden := fs.Int("hidden", 64, "dimensión de la capa oculta")
	lr := fs.Float64("lr", 0.025, "tasa de aprendizaje")
	if err := fs.Parse(args); err != nil {
		return err
	}
	textBytes, err := os.ReadFile(*dataPath)
	if err != nil {
		return fmt.Errorf("leer corpus: %w", err)
	}
	corpus := strings.TrimSpace(string(textBytes))
	if len(strings.Fields(corpus)) < 20 {
		return fmt.Errorf("el corpus es demasiado pequeño: agregá al menos 20 palabras")
	}
	vocab := tokenizer.Build(corpus)
	ids := vocab.EncodeCorpus(corpus)
	neuralModel, err := model.New(vocab.Len(), model.Config{Context: *contextSize, EmbedDim: *embed, Hidden: *hidden}, 20261128)
	if err != nil {
		return err
	}
	fmt.Printf("IA-GO: vocabulario=%d tokens, secuencia=%d tokens, parámetros=%d\n", vocab.Len(), len(ids), parameterCount(neuralModel.State()))
	started := time.Now()
	losses, err := neuralModel.Train(ids, *epochs, *lr)
	if err != nil {
		return err
	}
	fmt.Printf("Pérdida: %.4f → %.4f | tiempo: %s\n", losses[0], losses[len(losses)-1], time.Since(started).Round(time.Millisecond))
	if err := checkpoint.Save(*outPath, vocab, neuralModel); err != nil {
		return fmt.Errorf("guardar checkpoint: %w", err)
	}
	fmt.Println("Modelo guardado en", *outPath)
	return nil
}

func parameterCount(s model.State) int {
	return len(s.Embeddings) + len(s.W1) + len(s.B1) + len(s.W2) + len(s.B2)
}

func chat(args []string) error {
	fs := flag.NewFlagSet("chat", flag.ContinueOnError)
	modelPath := fs.String("model", "models/iago.gob", "checkpoint a cargar")
	if err := fs.Parse(args); err != nil {
		return err
	}
	vocab, neuralModel, err := checkpoint.Load(*modelPath)
	if err != nil {
		return fmt.Errorf("cargar modelo: %w", err)
	}
	ag := agent.New(neuralModel, vocab)
	if err := ag.Register(tools.Calculator{}); err != nil {
		return err
	}
	scanner := bufio.NewScanner(os.Stdin)
	ag.Approve = func(ctx context.Context, tool agent.Tool, input string) (bool, error) {
		fmt.Printf("\nIA-GO solicita permiso para %q (%s). Entrada: %q\n", tool.Name(), tool.Description(), input)
		fmt.Print("¿Autorizar? [s/N]: ")
		if !scanner.Scan() {
			if err := scanner.Err(); err != nil {
				return false, err
			}
			return false, nil
		}
		answer := strings.ToLower(strings.TrimSpace(scanner.Text()))
		return answer == "s" || answer == "si" || answer == "sí", nil
	}
	fmt.Println("IA-GO lista. Escribí /salir para terminar. Herramienta: /calcular 12 * (3 + 4)")
	for {
		fmt.Print("Vos> ")
		if !scanner.Scan() {
			break
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "/salir" {
			break
		}
		if line == "" {
			continue
		}
		answer, err := ag.Reply(context.Background(), line)
		if err != nil {
			fmt.Println("IA-GO: error:", err)
			continue
		}
		fmt.Println("IA-GO>", answer)
	}
	if err := scanner.Err(); err != nil && err != io.EOF {
		return err
	}
	return nil
}
