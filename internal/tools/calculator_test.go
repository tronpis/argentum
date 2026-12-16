package tools

import (
	"context"
	"testing"
)

func TestCalculator(t *testing.T) {
	got, err := (Calculator{}).Execute(context.Background(), "(12 + 8) * 3 - 4 / 2")
	if err != nil {
		t.Fatal(err)
	}
	if got != "58" {
		t.Fatalf("resultado: %s; esperado 58", got)
	}
}

func TestCalculatorRejectsDivisionByZero(t *testing.T) {
	if _, err := (Calculator{}).Execute(context.Background(), "3 / (2 - 2)"); err == nil {
		t.Fatal("se esperaba error de división por cero")
	}
}
