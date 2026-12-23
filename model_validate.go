package main

import (
	"fmt"
	"math"
)

// Validate comprueba que el checkpoint conserva las dimensiones y los valores
// necesarios para ejecutar el modelo sin accesos fuera de rango ni NaN/Inf.
func (m *TransformerLM) Validate() error {
	if m == nil {
		return fmt.Errorf("el modelo es nil")
	}
	if m.Tokenizer == nil {
		return fmt.Errorf("falta el tokenizador")
	}
	if err := m.Tokenizer.Validate(); err != nil {
		return fmt.Errorf("tokenizador: %w", err)
	}
	if m.Dim < 1 || m.VocabSize < 256 {
		return fmt.Errorf("dimensión o vocabulario inválido")
	}
	maxInt := int(^uint(0) >> 1)
	if m.VocabSize > maxInt/m.Dim {
		return fmt.Errorf("el tamaño de embeddings desborda int")
	}
	if m.VocabSize != len(m.Tokenizer.Vocab) {
		return fmt.Errorf("VocabSize (%d) no coincide con el tokenizador (%d)", m.VocabSize, len(m.Tokenizer.Vocab))
	}
	if len(m.Embeddings) != m.VocabSize*m.Dim {
		return fmt.Errorf("embeddings: se esperaban %d valores y hay %d", m.VocabSize*m.Dim, len(m.Embeddings))
	}
	if err := validateFinite("embeddings", m.Embeddings); err != nil {
		return err
	}
	if m.Stack == nil {
		return fmt.Errorf("falta el stack Transformer")
	}
	if m.Stack.Dim != m.Dim || len(m.Stack.Blocks) == 0 {
		return fmt.Errorf("dimensión o cantidad de bloques del stack inválida")
	}
	if err := validateNorm("normalización final", m.Stack.Norm, m.Dim); err != nil {
		return err
	}

	for index, block := range m.Stack.Blocks {
		if block == nil || block.Attention == nil || block.FFN == nil {
			return fmt.Errorf("bloque %d incompleto", index)
		}
		a := block.Attention
		config, err := normalizeAttentionConfig(a.Config)
		if err != nil {
			return fmt.Errorf("bloque %d: %w", index, err)
		}
		if config.Dim != m.Dim || a.Config.Dim != m.Dim {
			return fmt.Errorf("bloque %d: dimensión de atención incompatible", index)
		}
		if a.Config.Heads != config.Heads || a.Config.KVHeads != config.KVHeads {
			return fmt.Errorf("bloque %d: configuración de cabezas inconsistente", index)
		}
		if err := validateNorm(fmt.Sprintf("bloque %d atención", index), a.Norm, m.Dim); err != nil {
			return err
		}
		if err := validateNorm(fmt.Sprintf("bloque %d FFN", index), block.FFNNorm, m.Dim); err != nil {
			return err
		}
		matrixSize := m.Dim * m.Dim
		for name, values := range map[string][]float64{
			"WQ": a.WQ, "WK": a.WK, "WV": a.WV, "WO": a.WO,
		} {
			if len(values) != matrixSize {
				return fmt.Errorf("bloque %d %s: tamaño de matriz inválido", index, name)
			}
			if err := validateFinite(fmt.Sprintf("bloque %d %s", index, name), values); err != nil {
				return err
			}
		}

		ffn := block.FFN
		if ffn.Dim != m.Dim || ffn.Intermediate < m.Dim {
			return fmt.Errorf("bloque %d: dimensiones SwiGLU inválidas", index)
		}
		if ffn.Intermediate > maxInt/m.Dim {
			return fmt.Errorf("bloque %d: tamaño SwiGLU desborda int", index)
		}
		inputSize := m.Dim * ffn.Intermediate
		outputSize := ffn.Intermediate * m.Dim
		for name, values := range map[string][]float64{
			"WUp": ffn.WUp, "WGate": ffn.WGate, "WDown": ffn.WDown,
		} {
			expected := inputSize
			if name == "WDown" {
				expected = outputSize
			}
			if len(values) != expected {
				return fmt.Errorf("bloque %d %s: tamaño de matriz inválido", index, name)
			}
			if err := validateFinite(fmt.Sprintf("bloque %d %s", index, name), values); err != nil {
				return err
			}
		}
		if block.MoE != nil {
			moe := block.MoE
			if err := moe.Config.Validate(); err != nil {
				return fmt.Errorf("bloque %d MoE: %w", index, err)
			}
			if moe.Config.NumShards != 1 || moe.Config.ModelDim != m.Dim {
				return fmt.Errorf("bloque %d MoE: configuración incompatible con el Transformer", index)
			}
			if moe.Router == nil || len(moe.Router.Bias) != moe.Config.NumExperts || len(moe.Router.Weights) != moe.Config.ModelDim*moe.Config.NumExperts {
				return fmt.Errorf("bloque %d MoE: router incompleto", index)
			}
			if err := validateFinite(fmt.Sprintf("bloque %d MoE router weights", index), moe.Router.Weights); err != nil {
				return err
			}
			if err := validateFinite(fmt.Sprintf("bloque %d MoE router bias", index), moe.Router.Bias); err != nil {
				return err
			}
			if err := validateNorm(fmt.Sprintf("bloque %d MoE norm", index), moe.Norm, m.Dim); err != nil {
				return err
			}
			if len(moe.Experts) != moe.Config.NumExperts {
				return fmt.Errorf("bloque %d MoE: cantidad de expertos inválida", index)
			}
			for expertID, expert := range moe.Experts {
				if expert == nil || expert.Dim != m.Dim || expert.Intermediate < m.Dim {
					return fmt.Errorf("bloque %d MoE experto %d: dimensiones inválidas", index, expertID)
				}
				if len(expert.WUp) != expert.Dim*expert.Intermediate || len(expert.WGate) != expert.Dim*expert.Intermediate || len(expert.WDown) != expert.Intermediate*expert.Dim {
					return fmt.Errorf("bloque %d MoE experto %d: tamaño de matriz inválido", index, expertID)
				}
				if err := validateFinite(fmt.Sprintf("bloque %d MoE experto %d WUp", index, expertID), expert.WUp); err != nil {
					return err
				}
				if err := validateFinite(fmt.Sprintf("bloque %d MoE experto %d WGate", index, expertID), expert.WGate); err != nil {
					return err
				}
				if err := validateFinite(fmt.Sprintf("bloque %d MoE experto %d WDown", index, expertID), expert.WDown); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func validateNorm(name string, norm RMSNorm, dim int) error {
	if len(norm.Weight) != dim {
		return fmt.Errorf("%s: cantidad de pesos inválida", name)
	}
	if norm.Eps <= 0 || math.IsNaN(norm.Eps) || math.IsInf(norm.Eps, 0) {
		return fmt.Errorf("%s: epsilon inválido", name)
	}
	return validateFinite(name, norm.Weight)
}

func validateFinite(name string, values []float64) error {
	for index, value := range values {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("%s[%d] no es finito", name, index)
		}
	}
	return nil
}
