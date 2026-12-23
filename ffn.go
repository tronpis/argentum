package main

import (
	"fmt"
	"math"
	"math/rand"
)

// SwiGLU es una FFN con dos proyecciones de entrada: una rama de contenido y
// una compuerta SiLU. La salida se proyecta de vuelta a la dimensión del modelo.
type SwiGLU struct {
	Dim, Intermediate int
	WUp, WGate, WDown []float64
}

func NewSwiGLU(dim, intermediate int, seed int64) *SwiGLU {
	if intermediate < dim {
		intermediate = dim
	}
	ffn := &SwiGLU{Dim: dim, Intermediate: intermediate, WUp: make([]float64, dim*intermediate), WGate: make([]float64, dim*intermediate), WDown: make([]float64, intermediate*dim)}
	r := rand.New(rand.NewSource(seed))
	scale := 1 / math.Sqrt(float64(dim))
	for _, matrix := range [][]float64{ffn.WUp, ffn.WGate, ffn.WDown} {
		for i := range matrix {
			matrix[i] = (r.Float64()*2 - 1) * scale
		}
	}
	return ffn
}

func silu(x float64) float64 {
	if x >= 0 {
		return x / (1 + math.Exp(-x))
	}
	exp := math.Exp(x)
	return x * exp / (1 + exp)
}

func (f *SwiGLU) project(input []float64, matrix []float64, rows, cols int) []float64 {
	output := make([]float64, cols)
	for j := 0; j < cols; j++ {
		for i := 0; i < rows; i++ {
			output[j] += input[i] * matrix[i*cols+j]
		}
	}
	return output
}

// Apply procesa un token. No mezcla posiciones: cada token se transforma de
// forma independiente después de la atención.
func (f *SwiGLU) Apply(input []float64) []float64 {
	up := f.project(input, f.WUp, f.Dim, f.Intermediate)
	gate := f.project(input, f.WGate, f.Dim, f.Intermediate)
	for i := range up {
		up[i] *= silu(gate[i])
	}
	return f.project(up, f.WDown, f.Intermediate, f.Dim)
}

type TransformerBlock struct {
	Attention *MaskedSelfAttention
	FFNNorm   RMSNorm
	FFN       *SwiGLU
	MoE       *MoETransformerBlock
}

func NewTransformerBlock(config AttentionConfig, intermediate int, seed int64) *TransformerBlock {
	attention := NewMaskedSelfAttention(config, seed)
	return &TransformerBlock{Attention: attention, FFNNorm: NewRMSNorm(config.Dim, 1e-6), FFN: NewSwiGLU(config.Dim, intermediate, seed+1)}
}

// NewTransformerBlockWithMoE mantiene la atención y sustituye únicamente la
// FFN por expertos locales. La fábrica antigua sigue creando bloques densos.
func NewTransformerBlockWithMoE(config AttentionConfig, intermediate int, moeConfig MoEConfig, seed int64) (*TransformerBlock, error) {
	block := NewTransformerBlock(config, intermediate, seed)
	if moeConfig.ModelDim == 0 {
		moeConfig.ModelDim = config.Dim
	}
	moe, err := NewMoETransformerBlock(moeConfig, seed+1)
	if err != nil {
		return nil, err
	}
	if moe.Config.ModelDim != config.Dim {
		return nil, fmt.Errorf("dim MoE (%d) y Transformer (%d) difieren", moe.Config.ModelDim, config.Dim)
	}
	block.MoE = moe
	return block, nil
}

func (b *TransformerBlock) applyFFN(input []float64) []float64 {
	if b.MoE != nil {
		return b.MoE.Append(input)
	}
	return addResidual(input, b.FFN.Apply(b.FFNNorm.Apply(input)))
}

func (b *TransformerBlock) Forward(sequence [][]float64) [][]float64 {
	attended := b.Attention.Forward(sequence)
	for i := range attended {
		attended[i] = b.applyFFN(attended[i])
	}
	return attended
}

func (b *TransformerBlock) Append(cache *KVCache, input []float64, position int) []float64 {
	return b.applyFFN(b.Attention.Append(cache, input, position))
}
