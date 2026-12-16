// Package tensor provides small, dependency-free n-dimensional tensor primitives.
// It is the numerical foundation for the future Transformer implementation.
package tensor

import (
	"errors"
	"fmt"
	"math"
)

type Tensor struct {
	Shape []int
	Data  []float64
}

func New(shape ...int) (*Tensor, error) {
	size, err := elementCount(shape)
	if err != nil {
		return nil, err
	}
	return &Tensor{Shape: append([]int(nil), shape...), Data: make([]float64, size)}, nil
}

func FromData(data []float64, shape ...int) (*Tensor, error) {
	size, err := elementCount(shape)
	if err != nil {
		return nil, err
	}
	if size != len(data) {
		return nil, fmt.Errorf("la forma requiere %d elementos y se recibieron %d", size, len(data))
	}
	return &Tensor{Shape: append([]int(nil), shape...), Data: append([]float64(nil), data...)}, nil
}

func elementCount(shape []int) (int, error) {
	if len(shape) == 0 {
		return 0, errors.New("un tensor necesita al menos una dimensión")
	}
	size := 1
	maxInt := int(^uint(0) >> 1)
	for _, dim := range shape {
		if dim <= 0 {
			return 0, fmt.Errorf("dimensión inválida: %d", dim)
		}
		if size > maxInt/dim {
			return 0, errors.New("el tamaño del tensor desborda int")
		}
		size *= dim
	}
	return size, nil
}

func (t *Tensor) Clone() *Tensor {
	if t == nil {
		return nil
	}
	return &Tensor{Shape: append([]int(nil), t.Shape...), Data: append([]float64(nil), t.Data...)}
}

func (t *Tensor) Rank() int {
	if t == nil {
		return 0
	}
	return len(t.Shape)
}

func (t *Tensor) Validate() error {
	if t == nil {
		return errors.New("tensor nil")
	}
	size, err := elementCount(t.Shape)
	if err != nil {
		return err
	}
	if size != len(t.Data) {
		return fmt.Errorf("tensor inconsistente: forma=%v, datos=%d", t.Shape, len(t.Data))
	}
	return nil
}

func MatMul(a, b *Tensor) (*Tensor, error) {
	if err := a.Validate(); err != nil {
		return nil, fmt.Errorf("matriz izquierda: %w", err)
	}
	if err := b.Validate(); err != nil {
		return nil, fmt.Errorf("matriz derecha: %w", err)
	}
	if a.Rank() != 2 || b.Rank() != 2 {
		return nil, errors.New("MatMul requiere dos tensores de rango 2")
	}
	rows, inner := a.Shape[0], a.Shape[1]
	if inner != b.Shape[0] {
		return nil, fmt.Errorf("dimensiones incompatibles: %v y %v", a.Shape, b.Shape)
	}
	cols := b.Shape[1]
	out, _ := New(rows, cols)
	for i := 0; i < rows; i++ {
		for k := 0; k < inner; k++ {
			av := a.Data[i*inner+k]
			for j := 0; j < cols; j++ {
				out.Data[i*cols+j] += av * b.Data[k*cols+j]
			}
		}
	}
	return out, nil
}

func Add(a, b *Tensor) (*Tensor, error) {
	if err := a.Validate(); err != nil {
		return nil, err
	}
	if err := b.Validate(); err != nil {
		return nil, err
	}
	if !sameShape(a.Shape, b.Shape) {
		return nil, fmt.Errorf("no se pueden sumar formas %v y %v", a.Shape, b.Shape)
	}
	out := a.Clone()
	for i := range out.Data {
		out.Data[i] += b.Data[i]
	}
	return out, nil
}

func Tanh(input *Tensor) (*Tensor, error) {
	if err := input.Validate(); err != nil {
		return nil, err
	}
	out := input.Clone()
	for i, value := range out.Data {
		out.Data[i] = math.Tanh(value)
	}
	return out, nil
}

// SoftmaxLastDim normalizes each contiguous row along the last dimension.
func SoftmaxLastDim(input *Tensor) (*Tensor, error) {
	if err := input.Validate(); err != nil {
		return nil, err
	}
	width := input.Shape[len(input.Shape)-1]
	out := input.Clone()
	for start := 0; start < len(out.Data); start += width {
		maxValue := out.Data[start]
		for j := 1; j < width; j++ {
			if out.Data[start+j] > maxValue {
				maxValue = out.Data[start+j]
			}
		}
		total := 0.0
		for j := 0; j < width; j++ {
			out.Data[start+j] = math.Exp(out.Data[start+j] - maxValue)
			total += out.Data[start+j]
		}
		for j := 0; j < width; j++ {
			out.Data[start+j] /= total
		}
	}
	return out, nil
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
