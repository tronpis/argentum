// Package agent provides a permission-aware tool runtime around the language model.
package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"
)

// Brain is implemented by the repository's TransformerLM.
type Brain interface {
	Generate(prompt string, length int, temperature float64, seed int64) string
}

type Tool interface {
	Name() string
	Description() string
	RequiresApproval() bool
	Execute(context.Context, string) (string, error)
}

type ApprovalFunc func(context.Context, Tool, string) (bool, error)

type Agent struct {
	Brain Brain
	Tools map[string]Tool
	Approve ApprovalFunc
	MaxTokens int
	Temperature float64
	Seed int64
	history string
}

func New(brain Brain) *Agent {
	return &Agent{Brain: brain, Tools: make(map[string]Tool), MaxTokens: 160, Temperature: 0.8, Seed: 17}
}

func (a *Agent) Register(tool Tool) error {
	if tool == nil || strings.TrimSpace(tool.Name()) == "" {
		return errors.New("herramienta inválida")
	}
	if a.Tools == nil { a.Tools = make(map[string]Tool) }
	name := strings.ToLower(strings.TrimSpace(tool.Name()))
	if _, exists := a.Tools[name]; exists { return fmt.Errorf("la herramienta %q ya está registrada", name) }
	a.Tools[name] = tool
	return nil
}

// Reply routes explicit /tool commands to the registry. The model cannot
// invoke tools by emitting text: calls must use the explicit permission gate.
func (a *Agent) Reply(ctx context.Context, message string) (string, error) {
	if ctx == nil { ctx = context.Background() }
	trimmed := strings.TrimSpace(message)
	if trimmed == "" { return "", errors.New("el mensaje está vacío") }
	if strings.HasPrefix(trimmed, "/") { return a.callTool(ctx, trimmed) }
	if a.Brain == nil { return "", errors.New("no hay un cerebro cargado; entrená un Transformer primero") }
	prompt := a.history
	if prompt != "" { prompt += "\n" }
	prompt += "Usuario: " + trimmed + "\nIA-GO:"
	generated := a.Brain.Generate(prompt, a.MaxTokens, a.Temperature, a.Seed)
	// TransformerLM.Generate returns prompt + continuation; strip the prompt
	// so the CLI only displays the newly generated assistant response.
	answer := generated
	if strings.HasPrefix(generated, prompt) { answer = generated[len(prompt):] }
	answer = strings.TrimSpace(answer)
	if answer == "" { answer = "Todavía no tengo una respuesta útil. Necesito más entrenamiento en español." }
	a.history = prompt + " " + answer
	if len(a.history) > 6000 { a.history = a.history[len(a.history)-6000:] }
	return answer, nil
}

func (a *Agent) callTool(ctx context.Context, command string) (string, error) {
	parts := strings.SplitN(strings.TrimPrefix(command, "/"), " ", 2)
	name := strings.ToLower(parts[0])
	input := ""
	if len(parts) == 2 { input = strings.TrimSpace(parts[1]) }
	tool, ok := a.Tools[name]
	if !ok { return "", fmt.Errorf("herramienta desconocida %q", name) }
	if tool.RequiresApproval() {
		if a.Approve == nil { return "", fmt.Errorf("la herramienta %q requiere aprobación y no hay un aprobador configurado", name) }
		approved, err := a.Approve(ctx, tool, input)
		if err != nil { return "", err }
		if !approved { return "Ejecución cancelada: no se otorgó permiso.", nil }
	}
	result, err := tool.Execute(ctx, input)
	if err != nil { return "", fmt.Errorf("herramienta %s: %w", name, err) }
	return result, nil
}
