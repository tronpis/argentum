package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"time"
)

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
