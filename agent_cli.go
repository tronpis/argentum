package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/tronpis/argentum/internal/agent"
	"github.com/tronpis/argentum/internal/tools"
)

func runAgentChat(args []string) {
	fs := flag.NewFlagSet("chat", flag.ExitOnError)
	modelPath := fs.String("model", "transformer.gob", "checkpoint del Transformer entrenado")
	length := fs.Int("length", 160, "máximo de bytes generados por respuesta")
	temperature := fs.Float64("temperature", 0.8, "temperatura de generación")
	seed := fs.Int64("seed", time.Now().UnixNano(), "semilla de generación")
	_ = fs.Parse(args)

	lm, err := LoadTransformerLM(*modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "no se pudo cargar el Transformer: %v\n", err)
		fmt.Fprintln(os.Stderr, "Primero entrená uno con: go run . train-transformer -data corpus.txt -model transformer.gob")
		return
	}
	assistant := agent.New(lm)
	assistant.MaxTokens, assistant.Temperature, assistant.Seed = *length, *temperature, *seed
	if err := assistant.Register(tools.Calculator{}); err != nil {
		fmt.Fprintln(os.Stderr, "no se pudo registrar la calculadora:", err)
		return
	}

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 4096), 1024*1024)
	assistant.Approve = func(ctx context.Context, tool agent.Tool, input string) (bool, error) {
		fmt.Printf("\nIA-GO solicita permiso para %q (%s). Entrada: %q\n", tool.Name(), tool.Description(), input)
		fmt.Print("¿Autorizar? [s/N]: ")
		if !scanner.Scan() { return false, scanner.Err() }
		answer := strings.ToLower(strings.TrimSpace(scanner.Text()))
		return answer == "s" || answer == "si" || answer == "sí", nil
	}

	fmt.Println("IA-GO / Argentum — agente local")
	fmt.Println("Escribí /calcular 12 * (3 + 4) para usar la calculadora o /salir para terminar.")
	for {
		fmt.Print("Vos> ")
		if !scanner.Scan() { break }
		line := strings.TrimSpace(scanner.Text())
		if line == "/salir" { break }
		if line == "" { continue }
		answer, err := assistant.Reply(context.Background(), line)
		if err != nil { fmt.Println("IA-GO: error:", err); continue }
		fmt.Println("IA-GO>", answer)
	}
	if err := scanner.Err(); err != nil { fmt.Fprintln(os.Stderr, "error de lectura:", err) }
}

func runAgentCLI(args []string) {
	flags := flag.NewFlagSet("agent", flag.ExitOnError)
	modelPath := flags.String("model", "transformer.gob", "checkpoint del Transformer entrenado")
	prompt := flags.String("prompt", "", "mensaje para IA-GO")
	maxOutput := flags.Int("max-output", 512, "máximo de bytes nuevos generados")
	maxSteps := flags.Int("max-steps", 4, "máximo de llamadas a herramientas")
	temperature := flags.Float64("temperature", 0.8, "temperatura de generación")
	seed := flags.Int64("seed", time.Now().UnixNano(), "semilla de generación")
	_ = flags.Parse(args)

	if *prompt == "" {
		fmt.Fprintln(os.Stderr, "uso: go run . agent -model transformer.gob -prompt \"¿Cuánto es 12 * 8?\"")
		os.Exit(2)
	}
	model, err := LoadTransformerLM(*modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "no se pudo cargar el modelo: %v\n", err)
		os.Exit(1)
	}
	tools := NewToolRegistry()
	if err := tools.Register(CalculatorTool{}); err != nil {
		fmt.Fprintf(os.Stderr, "no se pudo registrar la calculadora: %v\n", err)
		os.Exit(1)
	}
	planner := &TransformerPlanner{
		Model:          model,
		MaxOutputBytes: *maxOutput,
		Temperature:    *temperature,
		Seed:           *seed,
	}
	agent := NewAgent(planner, tools)
	agent.MaxSteps = *maxSteps
	answer, err := agent.Run(context.Background(), *prompt)
	if err != nil {
		fmt.Fprintf(os.Stderr, "IA-GO: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(answer)
}
