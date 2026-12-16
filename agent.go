package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

// AgentTool expone una capacidad pequeña y explícita al agente.
// Las herramientas nunca reciben acceso directo al sistema operativo.
type AgentTool interface {
	Name() string
	Description() string
	RequiresApproval() bool
	Execute(context.Context, json.RawMessage) (string, error)
}

// ToolRegistry contiene únicamente las herramientas registradas por la aplicación.
type ToolRegistry struct {
	mu    sync.RWMutex
	tools map[string]AgentTool
}

func NewToolRegistry() *ToolRegistry {
	return &ToolRegistry{tools: make(map[string]AgentTool)}
}

func (r *ToolRegistry) Register(tool AgentTool) error {
	if r == nil {
		return errors.New("registro de herramientas nil")
	}
	if tool == nil || strings.TrimSpace(tool.Name()) == "" {
		return errors.New("la herramienta y su nombre son obligatorios")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.tools == nil {
		r.tools = make(map[string]AgentTool)
	}
	if _, exists := r.tools[tool.Name()]; exists {
		return fmt.Errorf("la herramienta %q ya está registrada", tool.Name())
	}
	r.tools[tool.Name()] = tool
	return nil
}

func (r *ToolRegistry) Get(name string) (AgentTool, bool) {
	if r == nil {
		return nil, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	tool, ok := r.tools[name]
	return tool, ok
}

func (r *ToolRegistry) List() []AgentTool {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.tools))
	for name := range r.tools {
		names = append(names, name)
	}
	sort.Strings(names)
	result := make([]AgentTool, 0, len(names))
	for _, name := range names {
		result = append(result, r.tools[name])
	}
	return result
}

// AgentPlanner traduce un prompt en una respuesta o una directiva de herramienta.
// La interfaz permite probar el runtime sin depender de la calidad del modelo.
type AgentPlanner interface {
	Generate(context.Context, string) (string, error)
}

// TransformerPlanner conecta el runtime con el TransformerLM implementado en Go.
type TransformerPlanner struct {
	Model          *TransformerLM
	MaxOutputBytes int
	Temperature    float64
	Seed           int64
}

func (p *TransformerPlanner) Generate(ctx context.Context, prompt string) (string, error) {
	if p == nil || p.Model == nil {
		return "", errors.New("el modelo Transformer no está cargado")
	}
	if ctx == nil {
		return "", errors.New("el contexto es obligatorio")
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	limit := p.MaxOutputBytes
	if limit <= 0 {
		limit = 512
	}
	if limit > 8192 {
		limit = 8192
	}
	temperature := p.Temperature
	if temperature <= 0 || math.IsNaN(temperature) || math.IsInf(temperature, 0) {
		temperature = 0.8
	}
	generated, err := p.Model.GenerateContext(ctx, prompt, limit, temperature, p.Seed)
	if err != nil {
		return "", err
	}
	// TransformerLM.GenerateContext devuelve prompt + continuación.
	return strings.TrimPrefix(generated, prompt), nil
}

// ToolApproval debe devolver true para autorizar una herramienta con efectos.
type ToolApproval func(context.Context, AgentTool, json.RawMessage) bool

// Agent coordina el planificador y un registro cerrado de herramientas.
type Agent struct {
	Planner   AgentPlanner
	Tools     *ToolRegistry
	Approval  ToolApproval
	MaxSteps  int
	MaxOutput int
}

func NewAgent(planner AgentPlanner, tools *ToolRegistry) *Agent {
	if tools == nil {
		tools = NewToolRegistry()
	}
	return &Agent{Planner: planner, Tools: tools, MaxSteps: 4, MaxOutput: 4096}
}

type toolDirective struct {
	Tool      string          "json:\"tool\""
	Arguments json.RawMessage "json:\"arguments\""
}

// parseToolDirective reconoce únicamente una directiva en la primera línea.
// El resto del texto nunca se interpreta como una orden.
func parseToolDirective(output string) (toolDirective, bool, error) {
	const prefix = "IA-GO-TOOL "
	line := strings.SplitN(strings.TrimSpace(output), "\n", 2)[0]
	if !strings.HasPrefix(line, prefix) {
		return toolDirective{}, false, nil
	}
	payload := strings.TrimSpace(strings.TrimPrefix(line, prefix))
	decoder := json.NewDecoder(strings.NewReader(payload))
	decoder.DisallowUnknownFields()
	var directive toolDirective
	if err := decoder.Decode(&directive); err != nil {
		return toolDirective{}, true, fmt.Errorf("directiva JSON inválida: %w", err)
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return toolDirective{}, true, errors.New("la directiva debe contener un único objeto JSON")
	}
	if strings.TrimSpace(directive.Tool) == "" || len(directive.Arguments) == 0 || bytes.Equal(directive.Arguments, []byte("null")) {
		return toolDirective{}, true, errors.New("la directiva requiere tool y arguments")
	}
	return directive, true, nil
}

// Run ejecuta un turno y permite varias llamadas de herramienta acotadas.
// Las directivas del modelo se consideran datos no confiables y se validan.
const (
	maxPlannerOutputBytes = 8192
	maxToolArgumentsBytes = 4096
	maxToolResultBytes    = 1024
	maxAgentPromptBytes   = 16 * 1024
)

// Run ejecuta un turno con límites independientes para llamadas reales,
// respuestas del planificador y argumentos no confiables.
func (a *Agent) Run(ctx context.Context, userInput string) (string, error) {
	if ctx == nil {
		return "", errors.New("el contexto es obligatorio")
	}
	if a == nil || a.Planner == nil {
		return "", errors.New("el planificador no está configurado")
	}
	if strings.TrimSpace(userInput) == "" {
		return "", errors.New("el mensaje del usuario está vacío")
	}
	if len(userInput) > 8192 {
		return "", errors.New("el mensaje supera el límite de 8192 bytes")
	}
	maxSteps := a.MaxSteps
	if maxSteps <= 0 {
		maxSteps = 4
	}
	if maxSteps > 16 {
		maxSteps = 16
	}
	maxOutput := a.MaxOutput
	if maxOutput <= 0 {
		maxOutput = 4096
	}
	if maxOutput > 16384 {
		maxOutput = 16384
	}

	// Los intentos inválidos o denegados no consumen llamadas ejecutadas,
	// pero todas las respuestas del planificador tienen un límite total.
	maxPlannerTurns := maxSteps*2 + 4
	plannerTurns := 0
	executedCalls := 0
	prompt := a.buildPrompt(userInput)

	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if len(prompt) > maxAgentPromptBytes {
			message := "El contexto de este turno alcanzó el límite de tamaño. No voy a seguir agregando contenido."
			return truncateText(message, maxOutput), nil
		}
		plannerTurns++
		if plannerTurns > maxPlannerTurns {
			return "No pude completar el turno dentro del límite de intentos del planificador.", nil
		}
		output, err := a.Planner.Generate(ctx, prompt)
		if err != nil {
			return "", fmt.Errorf("el planificador falló: %w", err)
		}
		if len(output) > maxPlannerOutputBytes {
			return "", fmt.Errorf("la salida del planificador supera el límite de %d bytes", maxPlannerOutputBytes)
		}
		output = strings.TrimSpace(output)
		directive, isDirective, parseErr := parseToolDirective(output)
		if !isDirective {
			return truncateText(output, maxOutput), nil
		}
		if parseErr != nil {
			prompt += "\nSistema: directiva rechazada (" + parseErr.Error() + "). Respondé en español sin ejecutar nada.\nAsistente:"
			continue
		}
		if len(directive.Arguments) > maxToolArgumentsBytes {
			prompt += fmt.Sprintf("\nSistema: los argumentos superan el límite de %d bytes. No se ejecutó la herramienta. Respondé sin repetir esa directiva.\nAsistente:", maxToolArgumentsBytes)
			continue
		}
		tool, exists := a.Tools.Get(directive.Tool)
		if !exists {
			prompt += "\nSistema: la herramienta solicitada no está registrada. Elegí una herramienta disponible o respondé al usuario.\nAsistente:"
			continue
		}
		if executedCalls >= maxSteps {
			message := "Alcancé el límite de llamadas ejecutadas a herramientas de este turno. No ejecuté más acciones."
			return truncateText(message, maxOutput), nil
		}
		if tool.RequiresApproval() && (a.Approval == nil || !a.Approval(ctx, tool, directive.Arguments)) {
			prompt += "\nResultado de herramienta: acción denegada porque no recibió aprobación explícita. No intentes repetirla; explicáselo al usuario.\nAsistente:"
			continue
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
		result, toolErr := tool.Execute(ctx, directive.Arguments)
		if toolErr != nil {
			result = "Error: " + toolErr.Error()
		}
		result = truncateText(result, maxToolResultBytes)
		executedCalls++
		prompt += "\nResultado de " + tool.Name() + ": " + result + "\nAsistente:"
	}
}

func (a *Agent) buildPrompt(userInput string) string {
	var b strings.Builder
	b.WriteString("Sos IA-GO, un agente de inteligencia artificial en español. Respondé con claridad y no inventes resultados.\n")
	b.WriteString("Las herramientas son capacidades limitadas. No afirmes haber ejecutado una herramienta si no recibiste su resultado.\n")
	b.WriteString("Para solicitar una herramienta, respondé en la primera línea exactamente así: IA-GO-TOOL {\"tool\":\"nombre\",\"arguments\":{...}}\n")
	b.WriteString("No escribas una llamada de herramienta dentro de una explicación normal. Si no necesitás herramientas, respondé directamente.\n")
	b.WriteString("Herramientas disponibles:\n")
	for _, tool := range a.Tools.List() {
		fmt.Fprintf(&b, "- %s: %s (requiere aprobación: %t)\n", tool.Name(), tool.Description(), tool.RequiresApproval())
	}
	b.WriteString("\nUsuario: ")
	b.WriteString(userInput)
	b.WriteString("\nAsistente:")
	return b.String()
}

func truncateText(value string, limit int) string {
	if limit <= 0 {
		return ""
	}
	value = strings.ToValidUTF8(value, "�")
	if len(value) <= limit {
		return value
	}
	const suffix = "…"
	if limit < len(suffix) {
		end := limit
		for end > 0 && !utf8.RuneStart(value[end]) {
			end--
		}
		return value[:end]
	}
	end := limit - len(suffix)
	for end > 0 && end < len(value) && !utf8.RuneStart(value[end]) {
		end--
	}
	return value[:end] + suffix
}

// CalculatorTool evalúa expresiones aritméticas; no usa eval ni ejecuta código.
type CalculatorTool struct{}

func (CalculatorTool) Name() string           { return "calculator" }
func (CalculatorTool) Description() string    { return "Resuelve expresiones aritméticas con +, -, *, / y paréntesis." }
func (CalculatorTool) RequiresApproval() bool { return false }

func (CalculatorTool) Execute(ctx context.Context, raw json.RawMessage) (string, error) {
	if ctx == nil {
		return "", errors.New("el contexto es obligatorio")
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	var args struct {
		Expression string "json:\"expression\""
	}
	if err := decoder.Decode(&args); err != nil {
		return "", fmt.Errorf("argumentos inválidos: %w", err)
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return "", errors.New("argumentos inválidos: se esperaba un único objeto JSON")
	}
	if len(args.Expression) == 0 || len(args.Expression) > 256 {
		return "", errors.New("la expresión debe tener entre 1 y 256 bytes")
	}
	parser := arithmeticParser{input: args.Expression}
	value, err := parser.parseExpression(0)
	if err != nil {
		return "", err
	}
	parser.skipSpaces()
	if parser.position != len(parser.input) {
		return "", fmt.Errorf("carácter inesperado en la posición %d", parser.position)
	}
	if math.IsNaN(value) || math.IsInf(value, 0) || math.Abs(value) > 1e15 {
		return "", errors.New("el resultado está fuera del rango permitido")
	}
	return strconv.FormatFloat(value, 'f', -1, 64), nil
}

type arithmeticParser struct {
	input    string
	position int
}

func (p *arithmeticParser) skipSpaces() {
	for p.position < len(p.input) && (p.input[p.position] == ' ' || p.input[p.position] == '\t' || p.input[p.position] == '\n' || p.input[p.position] == '\r') {
		p.position++
	}
}

func (p *arithmeticParser) parseExpression(depth int) (float64, error) {
	value, err := p.parseTerm(depth)
	if err != nil {
		return 0, err
	}
	for {
		p.skipSpaces()
		if p.position >= len(p.input) || (p.input[p.position] != '+' && p.input[p.position] != '-') {
			return value, nil
		}
		op := p.input[p.position]
		p.position++
		right, err := p.parseTerm(depth)
		if err != nil {
			return 0, err
		}
		if op == '+' {
			value += right
		} else {
			value -= right
		}
	}
}

func (p *arithmeticParser) parseTerm(depth int) (float64, error) {
	value, err := p.parseFactor(depth)
	if err != nil {
		return 0, err
	}
	for {
		p.skipSpaces()
		if p.position >= len(p.input) || (p.input[p.position] != '*' && p.input[p.position] != '/') {
			return value, nil
		}
		op := p.input[p.position]
		p.position++
		right, err := p.parseFactor(depth)
		if err != nil {
			return 0, err
		}
		if op == '*' {
			value *= right
		} else {
			if right == 0 {
				return 0, errors.New("división por cero")
			}
			value /= right
		}
	}
}

func (p *arithmeticParser) parseFactor(depth int) (float64, error) {
	if depth > 64 {
		return 0, errors.New("la expresión tiene demasiados niveles de paréntesis")
	}
	p.skipSpaces()
	if p.position >= len(p.input) {
		return 0, errors.New("falta un número")
	}
	switch p.input[p.position] {
	case '+':
		p.position++
		return p.parseFactor(depth + 1)
	case '-':
		p.position++
		value, err := p.parseFactor(depth + 1)
		if err != nil {
			return 0, err
		}
		return -value, nil
	case '(':
		p.position++
		value, err := p.parseExpression(depth + 1)
		if err != nil {
			return 0, err
		}
		p.skipSpaces()
		if p.position >= len(p.input) || p.input[p.position] != ')' {
			return 0, errors.New("falta cerrar un paréntesis")
		}
		p.position++
		return value, nil
	default:
		return p.parseNumber()
	}
}

func (p *arithmeticParser) parseNumber() (float64, error) {
	start := p.position
	digits := 0
	for p.position < len(p.input) && p.input[p.position] >= '0' && p.input[p.position] <= '9' {
		p.position++
		digits++
	}
	if p.position < len(p.input) && p.input[p.position] == '.' {
		p.position++
		for p.position < len(p.input) && p.input[p.position] >= '0' && p.input[p.position] <= '9' {
			p.position++
			digits++
		}
	}
	if digits == 0 {
		return 0, fmt.Errorf("se esperaba un número en la posición %d", start)
	}
	if p.position < len(p.input) && (p.input[p.position] == 'e' || p.input[p.position] == 'E') {
		p.position++
		if p.position < len(p.input) && (p.input[p.position] == '+' || p.input[p.position] == '-') {
			p.position++
		}
		exponentStart := p.position
		for p.position < len(p.input) && p.input[p.position] >= '0' && p.input[p.position] <= '9' {
			p.position++
		}
		if exponentStart == p.position {
			return 0, errors.New("exponente incompleto")
		}
	}
	value, err := strconv.ParseFloat(p.input[start:p.position], 64)
	if err != nil {
		return 0, fmt.Errorf("número inválido: %w", err)
	}
	return value, nil
}
