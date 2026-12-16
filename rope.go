package main

import "math"

// RotaryEmbedding codifica la posición rotando pares de dimensiones del vector.
// La base 10000 es la configuración habitual de RoPE; una base mayor puede
// resultar útil cuando se entrenan ventanas de contexto más largas.
type RotaryEmbedding struct {
	Base float64
}

func NewRotaryEmbedding(base float64) RotaryEmbedding {
	if base <= 1 || math.IsNaN(base) || math.IsInf(base, 0) {
		base = 10000
	}
	return RotaryEmbedding{Base: base}
}

func (r RotaryEmbedding) rotate(vector []float64, position int, inverse bool) {
	base := r.Base
	if base <= 1 || math.IsNaN(base) || math.IsInf(base, 0) {
		base = 10000
	}
	for i := 0; i+1 < len(vector); i += 2 {
		frequency := math.Pow(base, -float64(i)/float64(len(vector)))
		angle := float64(position) * frequency
		if inverse {
			angle = -angle
		}
		cosine, sine := math.Cos(angle), math.Sin(angle)
		x, y := vector[i], vector[i+1]
		vector[i] = x*cosine - y*sine
		vector[i+1] = x*sine + y*cosine
	}
}

func (r RotaryEmbedding) Apply(vector []float64, position int) {
	r.rotate(vector, position, false)
}

func (r RotaryEmbedding) ApplyInverse(vector []float64, position int) {
	r.rotate(vector, position, true)
}
