package tensor

import (
	"math"
	"testing"
)

func TestMatMul(t *testing.T) {
	a, _ := FromData([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	b, _ := FromData([]float64{7, 8, 9, 10, 11, 12}, 3, 2)
	got, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{58, 64, 139, 154}
	for i := range want {
		if got.Data[i] != want[i] {
			t.Fatalf("elemento %d: %v, esperado %v", i, got.Data[i], want[i])
		}
	}
}

func TestSoftmaxLastDim(t *testing.T) {
	x, _ := FromData([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	got, err := SoftmaxLastDim(x)
	if err != nil {
		t.Fatal(err)
	}
	for row := 0; row < 2; row++ {
		sum := 0.0
		for col := 0; col < 3; col++ {
			sum += got.Data[row*3+col]
		}
		if math.Abs(sum-1) > 1e-12 {
			t.Fatalf("la fila %d suma %f y no 1", row, sum)
		}
	}
}

func TestRejectsBadShape(t *testing.T) {
	if _, err := New(2, 0); err == nil {
		t.Fatal("se esperaba error por dimensión cero")
	}
	if _, err := FromData([]float64{1, 2}, 3); err == nil {
		t.Fatal("se esperaba error por tamaño")
	}
}
