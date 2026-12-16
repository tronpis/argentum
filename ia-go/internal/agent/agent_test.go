package agent

import (
	"context"
	"testing"

	"ia-go/internal/tokenizer"
)

type testTool struct{ approved bool }

func (t testTool) Name() string                                    { return "protegida" }
func (t testTool) Description() string                             { return "herramienta de prueba" }
func (t testTool) RequiresApproval() bool                          { return true }
func (t testTool) Execute(context.Context, string) (string, error) { return "ejecutada", nil }

func TestToolRequiresApproval(t *testing.T) {
	a := New(nil, tokenizer.Build("hola mundo"))
	if err := a.Register(testTool{}); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Reply(context.Background(), "/protegida dato"); err == nil {
		t.Fatal("la herramienta no debe ejecutarse sin aprobador")
	}
	a.Approve = func(context.Context, Tool, string) (bool, error) { return false, nil }
	got, err := a.Reply(context.Background(), "/protegida dato")
	if err != nil {
		t.Fatal(err)
	}
	if got != "Ejecución cancelada: no se otorgó permiso." {
		t.Fatalf("respuesta inesperada: %s", got)
	}
}

func TestApprovedToolExecutes(t *testing.T) {
	a := New(nil, tokenizer.Build("hola mundo"))
	if err := a.Register(testTool{}); err != nil {
		t.Fatal(err)
	}
	a.Approve = func(context.Context, Tool, string) (bool, error) { return true, nil }
	got, err := a.Reply(context.Background(), "/protegida dato")
	if err != nil {
		t.Fatal(err)
	}
	if got != "ejecutada" {
		t.Fatalf("respuesta inesperada: %s", got)
	}
}
