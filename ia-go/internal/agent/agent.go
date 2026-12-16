// Package agent provides a permission-aware tool runtime around the language model.
package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"ia-go/internal/model"
	"ia-go/internal/tokenizer"
)

type Tool interface {
	Name() string
	Description() string
	RequiresApproval() bool
	Execute(context.Context, string) (string, error)
}

type ApprovalFunc func(context.Context, Tool, string) (bool, error)

type Brain interface {
	Generate(promptIDs []int, maxTokens int, temperature float64, seed int64) ([]int, error)
}

type Agent struct {
	Brain       Brain
	Vocabulary  *tokenizer.Vocabulary
	Tools       map[string]Tool
	Approve     ApprovalFunc
	MaxTokens   int
	Temperature float64
}

func New(brain Brain, vocab *tokenizer.Vocabulary) *Agent {
	return &Agent{
		Brain: brain, Vocabulary: vocab, Tools: make(map[string]Tool),
		MaxTokens: 48, Temperature: 0.85,
	}
}

func (a *Agent) Register(tool Tool) error {
	if tool == nil || strings.TrimSpace(tool.Name()) == "" {
		return errors.New("herramienta inválida")
	}
	if a.Tools == nil {
		a.Tools = make(map[string]Tool)
	}
	name := strings.ToLower(tool.Name())
	if _, exists := a.Tools[name]; exists {
		return fmt.Errorf("la herramienta %q ya está registrada", name)
	}
	a.Tools[name] = tool
	return nil
}

// Reply handles explicit /tool commands. Ordinary messages go to the neural
// language model. Tool auto-selection is intentionally not enabled yet: the
// model must learn a constrained action format before it can choose tools.
func (a *Agent) Reply(ctx context.Context, message string) (string, error) {
	if a.Vocabulary == nil {
		return "", errors.New("el agente no tiene vocabulario")
	}
	trimmed := strings.TrimSpace(message)
	if strings.HasPrefix(trimmed, "/") {
		return a.callTool(ctx, trimmed)
	}
	if a.Brain == nil {
		return "", errors.New("el agente no tiene un modelo cargado; entrená uno primero")
	}
	prompt := a.Vocabulary.Encode(message)
	ids, err := a.Brain.Generate(prompt, a.MaxTokens, a.Temperature, 17)
	if err != nil {
		return "", err
	}
	answer := strings.TrimSpace(a.Vocabulary.Decode(ids))
	if answer == "" {
		return "Todavía no aprendí una respuesta útil. Necesito más entrenamiento en español.", nil
	}
	return answer, nil
}

func (a *Agent) callTool(ctx context.Context, command string) (string, error) {
	parts := strings.SplitN(strings.TrimPrefix(command, "/"), " ", 2)
	name := strings.ToLower(parts[0])
	input := ""
	if len(parts) == 2 {
		input = strings.TrimSpace(parts[1])
	}
	tool, ok := a.Tools[name]
	if !ok {
		return "", fmt.Errorf("herramienta desconocida %q", name)
	}
	if tool.RequiresApproval() {
		if a.Approve == nil {
			return "", fmt.Errorf("la herramienta %q requiere aprobación y no hay un aprobador configurado", name)
		}
		approved, err := a.Approve(ctx, tool, input)
		if err != nil {
			return "", err
		}
		if !approved {
			return "Ejecución cancelada: no se otorgó permiso.", nil
		}
	}
	result, err := tool.Execute(ctx, input)
	if err != nil {
		return "", fmt.Errorf("herramienta %s: %w", name, err)
	}
	return result, nil
}

// Compile-time check that the concrete MLP can be used as the agent's Brain.
var _ Brain = (*model.Model)(nil)
