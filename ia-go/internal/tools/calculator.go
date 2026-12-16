// Package tools contains built-in tools whose behavior is explicit and bounded.
package tools

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"
)

type Calculator struct{}

func (Calculator) Name() string { return "calcular" }
func (Calculator) Description() string {
	return "Resuelve expresiones aritméticas con +, -, *, / y paréntesis."
}
func (Calculator) RequiresApproval() bool { return false }
func (Calculator) Execute(ctx context.Context, expression string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	p := parser{input: strings.TrimSpace(expression)}
	if p.input == "" {
		return "", errors.New("escribí una expresión, por ejemplo: /calcular (12 + 8) * 3")
	}
	value, err := p.parseExpression()
	if err != nil {
		return "", err
	}
	p.skipSpaces()
	if p.pos != len(p.input) {
		return "", fmt.Errorf("carácter inesperado %q", p.input[p.pos])
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return "", errors.New("el resultado no es un número finito")
	}
	return strconv.FormatFloat(value, 'f', -1, 64), nil
}

type parser struct {
	input string
	pos   int
}

func (p *parser) skipSpaces() {
	for p.pos < len(p.input) && unicode.IsSpace(rune(p.input[p.pos])) {
		p.pos++
	}
}
func (p *parser) eat(ch byte) bool {
	p.skipSpaces()
	if p.pos < len(p.input) && p.input[p.pos] == ch {
		p.pos++
		return true
	}
	return false
}
func (p *parser) parseExpression() (float64, error) {
	value, err := p.parseTerm()
	if err != nil {
		return 0, err
	}
	for {
		if p.eat('+') {
			rhs, e := p.parseTerm()
			if e != nil {
				return 0, e
			}
			value += rhs
		} else if p.eat('-') {
			rhs, e := p.parseTerm()
			if e != nil {
				return 0, e
			}
			value -= rhs
		} else {
			return value, nil
		}
	}
}
func (p *parser) parseTerm() (float64, error) {
	value, err := p.parseFactor()
	if err != nil {
		return 0, err
	}
	for {
		if p.eat('*') {
			rhs, e := p.parseFactor()
			if e != nil {
				return 0, e
			}
			value *= rhs
		} else if p.eat('/') {
			rhs, e := p.parseFactor()
			if e != nil {
				return 0, e
			}
			if rhs == 0 {
				return 0, errors.New("división por cero")
			}
			value /= rhs
		} else {
			return value, nil
		}
	}
}
func (p *parser) parseFactor() (float64, error) {
	p.skipSpaces()
	if p.eat('+') {
		return p.parseFactor()
	}
	if p.eat('-') {
		v, err := p.parseFactor()
		return -v, err
	}
	if p.eat('(') {
		v, err := p.parseExpression()
		if err != nil {
			return 0, err
		}
		if !p.eat(')') {
			return 0, errors.New("falta cerrar un paréntesis")
		}
		return v, nil
	}
	start := p.pos
	dots := 0
	for p.pos < len(p.input) {
		ch := p.input[p.pos]
		if ch >= '0' && ch <= '9' {
			p.pos++
			continue
		}
		if ch == '.' {
			dots++
			p.pos++
			if dots > 1 {
				return 0, errors.New("número decimal inválido")
			}
			continue
		}
		break
	}
	if start == p.pos {
		return 0, errors.New("se esperaba un número")
	}
	return strconv.ParseFloat(p.input[start:p.pos], 64)
}
