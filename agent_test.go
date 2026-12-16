package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

type scriptedPlanner struct {
	responses []string
	index     int
}

func (p *scriptedPlanner) Generate(context.Context, string) (string, error) {
	if p.index >= len(p.responses) {
		return "No tengo otra respuesta.", nil
	}
	response := p.responses[p.index]
	p.index++
	return response, nil
}

type approvalTestTool struct{ executed bool }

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
	for _, output := range []string{
		"IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{},\"extra\":true}",
		"IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{}} basura",
		"Texto normal IA-GO-TOOL {\"tool\":\"calculator\",\"arguments\":{}}",
	} {
		_, found, err := parseToolDirective(output)
		if strings.HasPrefix(output, "IA-GO-TOOL ") && (!found || err == nil) {
			t.Errorf("se aceptó directiva incorrecta: %s", output)
		}
	}
}
