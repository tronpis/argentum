package main

import "math"

// RMSNorm normaliza por la raíz cuadrática media sin restar la media. Es la
// normalización Pre-Norm habitual en bloques Transformer modernos.
type RMSNorm struct {
	Weight []float64
	Eps    float64
}

func NewRMSNorm(dim int, eps float64) RMSNorm {
	if eps <= 0 {
		eps = 1e-6
	}
	weight := make([]float64, dim)
	for i := range weight {
		weight[i] = 1
	}
	return RMSNorm{Weight: weight, Eps: eps}
}

func (n RMSNorm) Apply(input []float64) []float64 {
	output := make([]float64, len(input))
	meanSquare := 0.0
	for _, value := range input {
		meanSquare += value * value
	}
	meanSquare /= float64(len(input))
	invRMS := 1 / math.Sqrt(meanSquare+n.Eps)
	for i, value := range input {
		weight := 1.0
		if i < len(n.Weight) {
			weight = n.Weight[i]
		}
		output[i] = value * invRMS * weight
	}
	return output
}

func addResidual(input, branch []float64) []float64 {
	output := make([]float64, len(input))
	for i := range input {
		output[i] = input[i]
		if i < len(branch) {
			output[i] += branch[i]
		}
	}
	return output
}
