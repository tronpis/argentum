package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

type scriptedPlanner struct {
	responses []string
	prompts   []string
	index     int
}

func (p *scriptedPlanner) Generate(_ context.Context, prompt string) (string, error) {
	p.prompts = append(p.prompts, prompt)
	if p.index >= len(p.responses) {
		return "No tengo otra respuesta.", nil
	}
	response := p.responses[p.index]
	p.index++
	return response, nil
}

type approvalTestTool struct{ executed bool }

type recordingTestTool struct {
	executed bool
	output   string
}

func (t *recordingTestTool) Name() string { return "record" }
func (t *recordingTestTool) Description() string { return "herramienta de prueba" }
func (t *recordingTestTool) RequiresApproval() bool { return false }
func (t *recordingTestTool) Execute(context.Context, json.RawMessage) (string, error) {
	t.executed = true
	if t.output != "" { return t.output, nil }
	return "registrado", nil
}

// cancelAfterContext cancela de manera determinista después de N consultas a Err.
type cancelAfterContext struct {
	checks   int
	cancelAt int
}
func (c *cancelAfterContext) Deadline() (time.Time, bool) { return time.Time{}, false }
func (c *cancelAfterContext) Done() <-chan struct{} { return nil }
func (c *cancelAfterContext) Err() error {
	c.checks++
	if c.checks >= c.cancelAt { return context.Canceled }
	return nil
}
func (c *cancelAfterContext) Value(any) any { return nil }

func (t *approvalTestTool) Name() string           { return "external" }
func (t *approvalTestTool) Description() string    { return "herramienta de prueba con efectos" }
func (t *approvalTestTool) RequiresApproval() bool { return true }
func (t *approvalTestTool) Execute(context.Context, json.RawMessage) (string, error) {
	t.executed = true
	return "ejecutada", nil
}

func TestCalculatorTool(t *testing.T) {
	tool := CalculatorTool{}
	output, err := tool.Execute(context.Background(), json.RawMessage("{\"expression\":\"(12 + 8) * 3 - 4 / 2\"}"))
	if err != nil {
		t.Fatal(err)
	}
	if output != "58" {
		t.Fatalf("resultado inesperado: %s", output)
	}
}

func TestCalculatorRejectsInvalidExpressions(t *testing.T) {
	tool := CalculatorTool{}
	for _, expression := range []string{"1 / 0", "os.Remove('/')", "1 +", "1;2"} {
		raw, _ := json.Marshal(map[string]string{"expression": expression})
		if _, err := tool.Execute(context.Background(), raw); err == nil {
			t.Errorf("se aceptó una expresión inválida: %q", expression)
		}
	}
}

func TestAgentExecutesRegisteredToolThenAnswers(t *testing.T) {
	planner := &scriptedPlanner{responses: []string{
		"IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{\"expression\":\"(12 + 8) * 3\"}}",
		"El resultado es 60.",
	}}
	registry := NewToolRegistry()
	if err := registry.Register(CalculatorTool{}); err != nil {
		t.Fatal(err)
	}
	agent := NewAgent(planner, registry)
	answer, err := agent.Run(context.Background(), "¿Cuánto es (12 + 8) * 3?")
	if err != nil {
		t.Fatal(err)
	}
	if answer != "El resultado es 60." {
		t.Fatalf("respuesta inesperada: %q", answer)
	}
	if planner.index != 2 {
		t.Fatalf("se esperaban dos pasos del planificador; recibidos %d", planner.index)
	}
	if len(planner.prompts) < 2 || !strings.Contains(planner.prompts[1], "Resultado de calculator: 60") {
		t.Fatalf("el resultado de la calculadora no llegó al segundo prompt: %#v", planner.prompts)
	}
}

func TestAgentRequiresApprovalForEffectfulTools(t *testing.T) {
	planner := &scriptedPlanner{responses: []string{
		"IA-GO-TOOL {\"tool\":\"external\",\"arguments\":{}}",
		"La acción no fue autorizada.",
	}}
	registry := NewToolRegistry()
	external := &approvalTestTool{}
	if err := registry.Register(external); err != nil {
		t.Fatal(err)
	}
	agent := NewAgent(planner, registry)
	answer, err := agent.Run(context.Background(), "Hacé algo externo.")
	if err != nil {
		t.Fatal(err)
	}
	if external.executed {
		t.Fatal("se ejecutó una herramienta sin aprobación")
	}
	if !strings.Contains(answer, "autorizada") {
		t.Fatalf("respuesta inesperada: %q", answer)
	}
}

func TestToolDirectiveMustBeStrictJSON(t *testing.T) {
	cases := []struct {
		output string
		wantFound bool
		wantErr bool
	}{
		{output: "IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{},\"extra\":true}", wantFound: true, wantErr: true},
		{output: "IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{}} basura", wantFound: true, wantErr: true},
		{output: "Texto normal IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{}}", wantFound: false, wantErr: false},
	}
	for _, tc := range cases {
		_, found, err := parseToolDirective(tc.output)
		if found != tc.wantFound || (err != nil) != tc.wantErr {
			t.Errorf("parseToolDirective(%q) = found %t, err %v; esperado found %t, error %t", tc.output, found, err, tc.wantFound, tc.wantErr)
		}
	}
}

func TestAgentRejectsOversizedPlannerOutput(t *testing.T) {
	planner := &scriptedPlanner{responses: []string{"IA-GO-TOOL " + strings.Repeat("x", maxPlannerOutputBytes)}}
	registry := NewToolRegistry()
	tool := &recordingTestTool{}
	if err := registry.Register(tool); err != nil { t.Fatal(err) }
	agent := NewAgent(planner, registry)
	if _, err := agent.Run(context.Background(), "probar límite"); err == nil {
		t.Fatal("se aceptó una salida del planificador demasiado grande")
	}
	if tool.executed { t.Fatal("se ejecutó una herramienta desde una salida demasiado grande") }
}

func TestAgentRejectsOversizedToolArgumentsWithoutConsumingCallBudget(t *testing.T) {
	payload, err := json.Marshal(map[string]string{"payload": strings.Repeat("x", maxToolArgumentsBytes)})
	if err != nil { t.Fatal(err) }
	planner := &scriptedPlanner{responses: []string{
		"IA-GO-TOOL " + string(mustJSONDirective("record", payload)),
		"Los argumentos fueron rechazados.",
	}}
	registry := NewToolRegistry()
	tool := &recordingTestTool{}
	if err := registry.Register(tool); err != nil { t.Fatal(err) }
	agent := NewAgent(planner, registry)
	agent.MaxSteps = 1
	answer, err := agent.Run(context.Background(), "probar argumentos")
	if err != nil { t.Fatal(err) }
	if tool.executed { t.Fatal("se ejecutó una herramienta con argumentos demasiado grandes") }
	if answer != "Los argumentos fueron rechazados." { t.Fatalf("respuesta inesperada: %q", answer) }
	if len(planner.prompts) < 2 || !strings.Contains(planner.prompts[1], "superan el límite") {
		t.Fatalf("no se informó al planificador del rechazo: %#v", planner.prompts)
	}
}

func mustJSONDirective(name string, arguments []byte) []byte {
	// El helper devuelve el objeto JSON de la directiva sin el prefijo externo.
	var encoded []byte
	encoded = append(encoded, []byte("{\"tool\":")...)
	nameJSON, _ := json.Marshal(name)
	encoded = append(encoded, nameJSON...)
	encoded = append(encoded, []byte(",\"arguments\":")...)
	encoded = append(encoded, arguments...)
	encoded = append(encoded, '}')
	return encoded
}

func TestInvalidPlannerAttemptDoesNotConsumeExecutedToolBudget(t *testing.T) {
	planner := &scriptedPlanner{responses: []string{
		"IA-GO-TOOL {\"tool\":\"missing\",\"arguments\":{}}",
		"IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{\"expression\":\"6 * 7\"}}",
		"El resultado es 42.",
	}}
	registry := NewToolRegistry()
	if err := registry.Register(CalculatorTool{}); err != nil { t.Fatal(err) }
	agent := NewAgent(planner, registry)
	agent.MaxSteps = 1
	answer, err := agent.Run(context.Background(), "¿Cuánto es 6 por 7?")
	if err != nil { t.Fatal(err) }
	if answer != "El resultado es 42." { t.Fatalf("respuesta inesperada: %q", answer) }
	if planner.index != 3 { t.Fatalf("se esperaban 3 respuestas, llegaron %d", planner.index) }
	if !strings.Contains(planner.prompts[2], "Resultado de calculator: 42") {
		t.Fatalf("no llegó el resultado al siguiente prompt: %#v", planner.prompts)
	}
}

func TestTruncateTextStaysWithinByteLimitAndValidUTF8(t *testing.T) {
	for _, tc := range []struct{ value string; limit int }{
		{value: "abcd🌎xyz", limit: 7},
		{value: "a\xffbc", limit: 4},
		{value: "abcdef", limit: 2},
	} {
		got := truncateText(tc.value, tc.limit)
		if len(got) > tc.limit { t.Errorf("se excedió el límite: %d > %d", len(got), tc.limit) }
		if !utf8.ValidString(got) { t.Errorf("se devolvió UTF-8 inválido: %q", got) }
	}
}

func TestTransformerPlannerStripsPromptAndHonorsCancellation(t *testing.T) {
	model, err := NewTransformerLM(AttentionConfig{Dim: 4, Heads: 1, KVHeads: 1, RoPE: NewRotaryEmbedding(10000)}, 1, 8, 7)
	if err != nil { t.Fatal(err) }
	full := model.Generate("prompt", 1, 0.8, 11)
	planner := &TransformerPlanner{Model: model, MaxOutputBytes: 1, Temperature: 0.8, Seed: 11}
	got, err := planner.Generate(context.Background(), "prompt")
	if err != nil { t.Fatal(err) }
	if got != strings.TrimPrefix(full, "prompt") {
		t.Fatalf("la salida no coincide con la continuación del modelo: got %q, full %q", got, full)
	}

	cancelCtx := &cancelAfterContext{cancelAt: 2}
	if _, err := model.GenerateContext(cancelCtx, "hello", 4, 0.8, 1); err != context.Canceled {
		t.Fatalf("se esperaba cancelación durante el procesamiento del prompt, se obtuvo %v", err)
	}
}


func TestAgentBoundsAccumulatedPromptAndToolResult(t *testing.T) {
	directive := `IA-GO-TOOL {"tool":"record","arguments":{}}`
	responses := make([]string, 40)
	for i := range responses { responses[i] = directive }
	planner := &scriptedPlanner{responses: responses}
	registry := NewToolRegistry()
	tool := &recordingTestTool{output: strings.Repeat("r", maxToolResultBytes*4)}
	if err := registry.Register(tool); err != nil { t.Fatal(err) }
	agent := NewAgent(planner, registry)
	agent.MaxSteps = 16
	answer, err := agent.Run(context.Background(), "llenar el contexto")
	if err != nil { t.Fatal(err) }
	if !strings.Contains(answer, "límite de tamaño") {
		t.Fatalf("respuesta inesperada al alcanzar el límite: %q", answer)
	}
	if planner.index >= len(responses) { t.Fatal("el planificador no se detuvo al llegar al límite de contexto") }
	for i, prompt := range planner.prompts {
		if len(prompt) > maxAgentPromptBytes {
			t.Fatalf("el prompt %d excedió el límite: %d > %d", i, len(prompt), maxAgentPromptBytes)
		}
	}
	if !tool.executed { t.Fatal("la herramienta de prueba no llegó a ejecutarse") }
}

func TestAgentBoundsStepLimitMessage(t *testing.T) {
	directive := `IA-GO-TOOL {"tool":"calculator","arguments":{"expression":"1 + 1"}}`
	planner := &scriptedPlanner{responses: []string{directive, directive}}
	registry := NewToolRegistry()
	if err := registry.Register(CalculatorTool{}); err != nil { t.Fatal(err) }
	agent := NewAgent(planner, registry)
	agent.MaxSteps = 1
	agent.MaxOutput = 10
	answer, err := agent.Run(context.Background(), "repetir")
	if err != nil { t.Fatal(err) }
	if len(answer) > agent.MaxOutput {
		t.Fatalf("mensaje de límite excedió MaxOutput: %d > %d", len(answer), agent.MaxOutput)
	}
}
