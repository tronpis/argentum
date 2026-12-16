package agent

import (
	"context"
	"testing"
)

type testTool struct{}
func (testTool) Name() string { return "protegida" }
func (testTool) Description() string { return "herramienta de prueba" }
func (testTool) RequiresApproval() bool { return true }
func (testTool) Execute(context.Context, string) (string, error) { return "ejecutada", nil }

type testBrain struct{}
func (testBrain) Generate(string, int, float64, int64) string { return "respuesta de prueba" }

func TestToolRequiresApproval(t *testing.T) {
	a := New(testBrain{})
	if err := a.Register(testTool{}); err != nil { t.Fatal(err) }
	if _, err := a.Reply(context.Background(), "/protegida dato"); err == nil { t.Fatal("no debe ejecutarse sin aprobador") }
	a.Approve = func(context.Context, Tool, string) (bool, error) { return false, nil }
	got, err := a.Reply(context.Background(), "/protegida dato")
	if err != nil { t.Fatal(err) }
	if got != "Ejecución cancelada: no se otorgó permiso." { t.Fatalf("respuesta inesperada: %s", got) }
}

func TestApprovedToolExecutes(t *testing.T) {
	a := New(testBrain{})
	if err := a.Register(testTool{}); err != nil { t.Fatal(err) }
	a.Approve = func(context.Context, Tool, string) (bool, error) { return true, nil }
	got, err := a.Reply(context.Background(), "/protegida dato")
	if err != nil { t.Fatal(err) }
	if got != "ejecutada" { t.Fatalf("respuesta inesperada: %s", got) }
}

func TestBrainReceivesUserMessage(t *testing.T) {
	a := New(testBrain{})
	got, err := a.Reply(context.Background(), "Hola")
	if err != nil { t.Fatal(err) }
	if got != "respuesta de prueba" { t.Fatalf("respuesta inesperada: %s", got) }
}
