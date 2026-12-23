package main

import (
	"fmt"
	"math"
	"sort"
)

// MoETransformerBlock es una capa FFN local de expertos. La selección top-k es
// determinista; dentro del conjunto seleccionado, los pesos softmax siguen
// siendo continuos y por tanto diferenciables durante TrainFull.
type MoETransformerBlock struct {
	Config  MoEConfig
	Router  *Router
	Experts []*SwiGLU
	Norm    RMSNorm
}

func NewMoETransformerBlock(config MoEConfig, seed int64) (*MoETransformerBlock, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if config.NumShards != 1 {
		return nil, fmt.Errorf("MoETransformerBlock local requiere NumShards=1")
	}
	block := &MoETransformerBlock{
		Config:  config,
		Router:  NewRouter(config, seed),
		Experts: make([]*SwiGLU, config.NumExperts),
		Norm:    NewRMSNorm(config.ModelDim, 1e-6),
	}
	for i := range block.Experts {
		block.Experts[i] = NewSwiGLU(config.ModelDim, config.ExpertHiddenDim, seed+int64(i)+1)
	}
	return block, nil
}

func (m *MoETransformerBlock) topK(input []float64) ([]int, []float64) {
	type scored struct {
		expert int
		score  float64
	}
	scores := make([]scored, m.Config.NumExperts)
	for expert := range scores {
		score := m.Router.Bias[expert]
		for d := 0; d < m.Config.ModelDim; d++ {
			score += input[d] * m.Router.Weights[d*m.Config.NumExperts+expert]
		}
		scores[expert] = scored{expert, score}
	}
	sort.Slice(scores, func(i, j int) bool {
		if scores[i].score == scores[j].score {
			return scores[i].expert < scores[j].expert
		}
		return scores[i].score > scores[j].score
	})
	top := scores[:m.Config.ExpertsPerToken]
	maxScore := top[0].score
	weights := make([]float64, len(top))
	denominator := 0.0
	for i, item := range top {
		weights[i] = math.Exp(item.score - maxScore)
		denominator += weights[i]
	}
	for i := range weights {
		weights[i] /= denominator
	}
	experts := make([]int, len(top))
	for i := range top {
		experts[i] = top[i].expert
	}
	return experts, weights
}

func (m *MoETransformerBlock) forwardToken(input []float64) ([]float64, []int, []float64) {
	normalized := m.Norm.Apply(input)
	experts, weights := m.topK(normalized)
	output := make([]float64, len(input))
	for i, expert := range experts {
		value := m.Experts[expert].Apply(normalized)
		for d := range output {
			output[d] += weights[i] * value[d]
		}
	}
	return addResidual(input, output), experts, weights
}

// ForwardWithLoss devuelve la salida, la pérdida auxiliar de balance y la
// fracción de asignaciones que no pudieron ejecutarse (0 para esta ruta local).
func (m *MoETransformerBlock) ForwardWithLoss(sequence [][]float64) ([][]float64, float64, float64) {
	outputs := make([][]float64, len(sequence))
	loads := make([]float64, m.Config.NumExperts)
	probabilities := make([]float64, m.Config.NumExperts)
	for i, input := range sequence {
		output, experts, weights := m.forwardToken(input)
		outputs[i] = output
		for j, expert := range experts {
			loads[expert]++
			probabilities[expert] += weights[j]
		}
	}
	if len(sequence) == 0 {
		return outputs, 0, 0
	}
	denominator := float64(len(sequence) * m.Config.ExpertsPerToken)
	balance := 0.0
	for expert := range loads {
		load := loads[expert] / denominator
		probability := probabilities[expert] / float64(len(sequence))
		balance += load * probability
	}
	return outputs, balance * float64(m.Config.NumExperts), 0
}

func (m *MoETransformerBlock) Forward(sequence [][]float64) [][]float64 {
	outputs, _, _ := m.ForwardWithLoss(sequence)
	return outputs
}

func (m *MoETransformerBlock) Append(input []float64) []float64 {
	output, _, _ := m.forwardToken(input)
	return output
}
