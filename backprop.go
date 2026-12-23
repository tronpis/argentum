package main

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

const (
	opConst = iota
	opAdd
	opSub
	opMul
	opExp
	opLog
	opSqrt
	opTanh
	opInv
)

type adValue struct {
	value, grad float64
	a, b        *adValue
	op          int
}

type adGraph struct {
	nodes     []*adValue
	params    map[*float64]*adValue
	order     []*float64
	moeRoutes []adMoERoute
	moeZLoss  []*adValue
}

type adMoERoute struct {
	numExperts int
	experts    []int
	weights    []*adValue
}

func newADGraph() *adGraph { return &adGraph{params: make(map[*float64]*adValue)} }
func (g *adGraph) node(value float64, op int, a, b *adValue) *adValue {
	n := &adValue{value: value, op: op, a: a, b: b}
	g.nodes = append(g.nodes, n)
	return n
}
func (g *adGraph) constant(value float64) *adValue { return g.node(value, opConst, nil, nil) }
func (g *adGraph) parameter(pointer *float64) *adValue {
	if n, ok := g.params[pointer]; ok {
		return n
	}
	n := g.node(*pointer, opConst, nil, nil)
	g.params[pointer] = n
	g.order = append(g.order, pointer)
	return n
}
func (g *adGraph) add(a, b *adValue) *adValue { return g.node(a.value+b.value, opAdd, a, b) }
func (g *adGraph) sub(a, b *adValue) *adValue { return g.node(a.value-b.value, opSub, a, b) }
func (g *adGraph) mul(a, b *adValue) *adValue { return g.node(a.value*b.value, opMul, a, b) }
func (g *adGraph) exp(a *adValue) *adValue    { return g.node(math.Exp(a.value), opExp, a, nil) }
func (g *adGraph) log(a *adValue) *adValue {
	return g.node(math.Log(math.Max(a.value, 1e-12)), opLog, a, nil)
}
func (g *adGraph) sqrt(a *adValue) *adValue {
	return g.node(math.Sqrt(math.Max(a.value, 1e-12)), opSqrt, a, nil)
}
func (g *adGraph) inv(a *adValue) *adValue                  { return g.node(1/math.Max(a.value, 1e-12), opInv, a, nil) }
func (g *adGraph) tanh(a *adValue) *adValue                 { return g.node(math.Tanh(a.value), opTanh, a, nil) }
func (g *adGraph) scale(a *adValue, value float64) *adValue { return g.mul(a, g.constant(value)) }
func (g *adGraph) sum(values []*adValue) *adValue {
	result := g.constant(0)
	for _, value := range values {
		result = g.add(result, value)
	}
	return result
}

func (g *adGraph) backward(loss *adValue) {
	loss.grad = 1
	for i := len(g.nodes) - 1; i >= 0; i-- {
		n := g.nodes[i]
		if n.grad == 0 {
			continue
		}
		switch n.op {
		case opAdd:
			n.a.grad += n.grad
			n.b.grad += n.grad
		case opSub:
			n.a.grad += n.grad
			n.b.grad -= n.grad
		case opMul:
			n.a.grad += n.grad * n.b.value
			n.b.grad += n.grad * n.a.value
		case opExp:
			n.a.grad += n.grad * n.value
		case opLog:
			n.a.grad += n.grad / math.Max(n.a.value, 1e-12)
		case opSqrt:
			n.a.grad += n.grad / (2 * math.Max(n.value, 1e-12))
		case opTanh:
			n.a.grad += n.grad * (1 - n.value*n.value)
		case opInv:
			n.a.grad -= n.grad / (math.Max(n.a.value, 1e-12) * math.Max(n.a.value, 1e-12))
		}
	}
}

type trainParam struct {
	pointer       *float64
	first, second float64
}
type fullTransformerStep struct {
	loss   float64
	params []trainParam
}

func adVector(g *adGraph, values []float64) []*adValue {
	result := make([]*adValue, len(values))
	for i := range values {
		result[i] = g.constant(values[i])
	}
	return result
}
func adAddVectors(g *adGraph, a, b []*adValue) []*adValue {
	result := make([]*adValue, len(a))
	for i := range a {
		result[i] = g.add(a[i], b[i])
	}
	return result
}
func adProject(g *adGraph, input, matrix []*adValue, rows, cols int) []*adValue {
	result := make([]*adValue, cols)
	for col := 0; col < cols; col++ {
		result[col] = g.constant(0)
		for row := 0; row < rows; row++ {
			result[col] = g.add(result[col], g.mul(input[row], matrix[row*cols+col]))
		}
	}
	return result
}
func adRMSNorm(g *adGraph, input, weights []*adValue, eps float64) []*adValue {
	mean := g.constant(0)
	for _, value := range input {
		mean = g.add(mean, g.mul(value, value))
	}
	mean = g.scale(mean, 1/float64(len(input)))
	inverse := g.inv(g.sqrt(g.add(mean, g.constant(eps))))
	result := make([]*adValue, len(input))
	for i := range input {
		result[i] = g.mul(g.mul(input[i], inverse), weights[i])
	}
	return result
}

func adRotate(g *adGraph, vector []*adValue, position int, base float64) {
	for i := 0; i+1 < len(vector); i += 2 {
		frequency := math.Pow(base, -float64(i)/float64(len(vector)))
		cosine, sine := math.Cos(float64(position)*frequency), math.Sin(float64(position)*frequency)
		x, y := vector[i], vector[i+1]
		vector[i] = g.sub(g.scale(x, cosine), g.scale(y, sine))
		vector[i+1] = g.add(g.scale(x, sine), g.scale(y, cosine))
	}
}

func adLinearParams(g *adGraph, values []float64) []*adValue {
	result := make([]*adValue, len(values))
	for i := range values {
		result[i] = g.parameter(&values[i])
	}
	return result
}

func adMoEExpert(g *adGraph, input []*adValue, expert *SwiGLU) []*adValue {
	up := adProject(g, input, adLinearParams(g, expert.WUp), expert.Dim, expert.Intermediate)
	gate := adProject(g, input, adLinearParams(g, expert.WGate), expert.Dim, expert.Intermediate)
	for i := range up {
		sigmoid := g.inv(g.add(g.constant(1), g.exp(g.scale(gate[i], -1))))
		gate[i] = g.mul(up[i], g.mul(gate[i], sigmoid))
	}
	return adProject(g, gate, adLinearParams(g, expert.WDown), expert.Intermediate, expert.Dim)
}

// adMoEForward mantiene top-k discreto, pero deja diferenciables los logits
// seleccionados, su softmax y todos los parámetros de los expertos activos.
func adMoEForward(g *adGraph, block *TransformerBlock, input []*adValue) []*adValue {
	moe := block.MoE
	norm := adRMSNorm(g, input, adLinearParams(g, moe.Norm.Weight), moe.Norm.Eps)
	scores := make([]*adValue, moe.Config.NumExperts)
	for expert := range scores {
		score := adLinearParams(g, moe.Router.Bias)[expert]
		for d := 0; d < moe.Config.ModelDim; d++ {
			score = g.add(score, g.mul(norm[d], g.parameter(&moe.Router.Weights[d*moe.Config.NumExperts+expert])))
		}
		scores[expert] = score
	}
	selected := make([]int, moe.Config.NumExperts)
	for i := range selected {
		selected[i] = i
	}
	maxExpert := 0
	for expert := 1; expert < len(scores); expert++ {
		if scores[expert].value > scores[maxExpert].value {
			maxExpert = expert
		}
	}
	maxScoreNode := scores[maxExpert]
	allExponentials := make([]*adValue, len(scores))
	allDenominator := g.constant(0)
	for expert, score := range scores {
		allExponentials[expert] = g.exp(g.sub(score, maxScoreNode))
		allDenominator = g.add(allDenominator, allExponentials[expert])
	}
	logSumExp := g.add(g.log(allDenominator), maxScoreNode)
	g.moeZLoss = append(g.moeZLoss, g.mul(logSumExp, logSumExp))
	sort.Slice(selected, func(i, j int) bool {
		if scores[selected[i]].value == scores[selected[j]].value {
			return selected[i] < selected[j]
		}
		return scores[selected[i]].value > scores[selected[j]].value
	})
	selected = selected[:moe.Config.ExpertsPerToken]
	maxScore := scores[selected[0]].value
	weights := make([]*adValue, len(selected))
	denominator := g.constant(0)
	for i, expert := range selected {
		weights[i] = g.exp(g.sub(scores[expert], g.constant(maxScore)))
		denominator = g.add(denominator, weights[i])
	}
	for i := range weights {
		weights[i] = g.mul(weights[i], g.inv(denominator))
	}
	output := make([]*adValue, moe.Config.ModelDim)
	for d := range output {
		output[d] = g.constant(0)
	}
	for i, expert := range selected {
		value := adMoEExpert(g, norm, moe.Experts[expert])
		for d := range output {
			output[d] = g.add(output[d], g.mul(weights[i], value[d]))
		}
	}
	// Retain routing information so fullLoss can calculate the standard
	// N * sum(load_i * mean_probability_i) auxiliary loss over the whole batch.
	g.moeRoutes = append(g.moeRoutes, adMoERoute{numExperts: moe.Config.NumExperts, experts: selected, weights: weights})
	return adAddVectors(g, input, output)
}

func (m *TransformerLM) fullForward(g *adGraph, tokens []int) [][]*adValue {
	states := make([][]*adValue, len(tokens))
	for i, token := range tokens {
		vector := make([]*adValue, m.Dim)
		for d := 0; d < m.Dim; d++ {
			vector[d] = g.add(g.parameter(&m.Embeddings[token*m.Dim+d]), g.constant(positionalValue(i, d, m.Dim)))
		}
		states[i] = vector
	}
	for _, block := range m.Stack.Blocks {
		normWeights := adLinearParams(g, block.Attention.Norm.Weight)
		ffnNormWeights := adLinearParams(g, block.FFNNorm.Weight)
		wq, wk, wv, wo := adLinearParams(g, block.Attention.WQ), adLinearParams(g, block.Attention.WK), adLinearParams(g, block.Attention.WV), adLinearParams(g, block.Attention.WO)
		up, gate, down := adLinearParams(g, block.FFN.WUp), adLinearParams(g, block.FFN.WGate), adLinearParams(g, block.FFN.WDown)
		headDim := block.Attention.Config.Dim / block.Attention.Config.Heads
		groups := block.Attention.Config.Heads / block.Attention.Config.KVHeads
		keys := make([][][]*adValue, block.Attention.Config.KVHeads)
		values := make([][][]*adValue, block.Attention.Config.KVHeads)
		nextStates := make([][]*adValue, len(states))
		for position, input := range states {
			normalized := adRMSNorm(g, input, normWeights, block.Attention.Norm.Eps)
			q := adProject(g, normalized, wq, m.Dim, m.Dim)
			key := adProject(g, normalized, wk, m.Dim, m.Dim)
			value := adProject(g, normalized, wv, m.Dim, m.Dim)
			for head := 0; head < block.Attention.Config.KVHeads; head++ {
				k := append([]*adValue(nil), key[head*groups*headDim:(head*groups+1)*headDim]...)
				v := append([]*adValue(nil), value[head*groups*headDim:(head*groups+1)*headDim]...)
				adRotate(g, k, position, block.Attention.Config.RoPE.Base)
				keys[head] = append(keys[head], k)
				values[head] = append(values[head], v)
			}
			for head := 0; head < block.Attention.Config.Heads; head++ {
				adRotate(g, q[head*headDim:(head+1)*headDim], position, block.Attention.Config.RoPE.Base)
			}
			attention := make([]*adValue, m.Dim)
			for i := range attention {
				attention[i] = g.constant(0)
			}
			for head := 0; head < block.Attention.Config.Heads; head++ {
				kvHead := head / groups
				scores := make([]*adValue, len(keys[kvHead]))
				for pos, k := range keys[kvHead] {
					score := g.constant(0)
					for d := 0; d < headDim; d++ {
						score = g.add(score, g.mul(q[head*headDim+d], k[d]))
					}
					scores[pos] = g.scale(score, 1/math.Sqrt(float64(headDim)))
				}
				maxScore := math.Inf(-1)
				for _, score := range scores {
					if score.value > maxScore {
						maxScore = score.value
					}
				}
				probabilities := make([]*adValue, len(scores))
				denominator := g.constant(0)
				for i, score := range scores {
					probabilities[i] = g.exp(g.sub(score, g.constant(maxScore)))
					denominator = g.add(denominator, probabilities[i])
				}
				for i := range probabilities {
					probabilities[i] = g.mul(probabilities[i], g.inv(denominator))
				}
				for pos, v := range values[kvHead] {
					for d := 0; d < headDim; d++ {
						attention[head*headDim+d] = g.add(attention[head*headDim+d], g.mul(probabilities[pos], v[d]))
					}
				}
			}
			attended := adProject(g, attention, wo, m.Dim, m.Dim)
			state := adAddVectors(g, input, attended)
			if block.MoE != nil {
				nextStates[position] = adMoEForward(g, block, state)
				continue
			}
			normalizedFFN := adRMSNorm(g, state, ffnNormWeights, block.FFNNorm.Eps)
			upValue := adProject(g, normalizedFFN, up, m.Dim, block.FFN.Intermediate)
			gateValue := adProject(g, normalizedFFN, gate, m.Dim, block.FFN.Intermediate)
			for i := range upValue {
				sigmoid := g.inv(g.add(g.constant(1), g.exp(g.scale(gateValue[i], -1))))
				gateValue[i] = g.mul(upValue[i], g.mul(gateValue[i], sigmoid))
			}
			ffnValue := adProject(g, gateValue, down, block.FFN.Intermediate, m.Dim)
			nextStates[position] = adAddVectors(g, state, ffnValue)
		}
		states = nextStates
	}
	finalWeights := adLinearParams(g, m.Stack.Norm.Weight)
	outputs := make([][]*adValue, len(states))
	for i := range states {
		outputs[i] = adRMSNorm(g, states[i], finalWeights, m.Stack.Norm.Eps)
	}
	return outputs
}

func (m *TransformerLM) fullLoss(tokens []int) (*adGraph, *adValue) {
	g := newADGraph()
	states := m.fullForward(g, tokens[:len(tokens)-1])
	loss := g.constant(0)
	for position, state := range states {
		logits := make([]*adValue, m.VocabSize)
		target := int(tokens[position+1])
		for token := 0; token < m.VocabSize; token++ {
			logits[token] = g.constant(0)
			for d := 0; d < m.Dim; d++ {
				logits[token] = g.add(logits[token], g.mul(state[d], g.parameter(&m.Embeddings[token*m.Dim+d])))
			}
		}
		maxLogit := math.Inf(-1)
		for _, logit := range logits {
			if logit.value > maxLogit {
				maxLogit = logit.value
			}
		}
		exponentials := make([]*adValue, m.VocabSize)
		denominator := g.constant(0)
		for token, logit := range logits {
			exponentials[token] = g.exp(g.sub(logit, g.constant(maxLogit)))
			denominator = g.add(denominator, exponentials[token])
		}
		logSumExp := g.add(g.log(denominator), g.constant(maxLogit))
		loss = g.add(loss, g.sub(logSumExp, logits[target]))
	}
	loss = g.scale(loss, 1/float64(len(states)))
	if len(g.moeRoutes) > 0 && m.MoELoadBalanceLossWeight > 0 {
		numExperts := g.moeRoutes[0].numExperts
		loads := make([]float64, numExperts)
		probabilities := make([]*adValue, numExperts)
		for expert := range probabilities {
			probabilities[expert] = g.constant(0)
		}
		for _, route := range g.moeRoutes {
			for i, expert := range route.experts {
				loads[expert]++
				probabilities[expert] = g.add(probabilities[expert], route.weights[i])
			}
		}
		totalAssignments := float64(len(g.moeRoutes))
		auxiliary := g.constant(0)
		for expert := range loads {
			load := loads[expert] / totalAssignments
			meanProbability := g.scale(probabilities[expert], 1/totalAssignments)
			auxiliary = g.add(auxiliary, g.scale(meanProbability, load))
		}
		loss = g.add(loss, g.scale(auxiliary, m.MoELoadBalanceLossWeight*float64(numExperts)))
	}
	if len(g.moeZLoss) > 0 && m.MoERouterZLossWeight > 0 {
		zLoss := g.constant(0)
		for _, value := range g.moeZLoss {
			zLoss = g.add(zLoss, value)
		}
		zLoss = g.scale(zLoss, 1/float64(len(g.moeZLoss)))
		loss = g.add(loss, g.scale(zLoss, m.MoERouterZLossWeight))
	}
	return g, loss
}

// TrainFull ejecuta backward sobre cada parámetro del stack: embeddings, Q/K/V/O,
// RMSNorm, residuales, RoPE y las tres proyecciones de SwiGLU.
// TrainFull applies complete reverse-mode gradients and AdamW to every
// Transformer parameter. Weight decay is decoupled from the gradient update.
func (m *TransformerLM) TrainFull(data []byte, steps, sequenceLength int, rate float64, seed int64) {
	tokens := m.Tokenizer.Encode(string(data))
	if len(tokens) < 2 {
		panic("el corpus debe tener al menos dos tokens BPE")
	}
	random := rand.New(rand.NewSource(seed))
	first := make(map[*float64]float64)
	second := make(map[*float64]float64)
	const beta1, beta2, epsilon, weightDecay = 0.9, 0.999, 1e-8, 0.01
	for step := 1; step <= steps; step++ {
		window := min(len(tokens), max(2, sequenceLength+1))
		start := random.Intn(max(1, len(tokens)-window+1))
		batch := tokens[start:min(len(tokens), start+window)]
		graph, loss := m.fullLoss(batch)
		graph.backward(loss)
		globalNorm := 0.0
		for _, node := range graph.params {
			globalNorm += node.grad * node.grad
		}
		globalNorm = math.Sqrt(globalNorm)
		clipScale := 1.0
		if globalNorm > 1 {
			clipScale = 1 / globalNorm
		}
		bias1 := 1 - math.Pow(beta1, float64(step))
		bias2 := 1 - math.Pow(beta2, float64(step))
		for pointer, node := range graph.params {
			gradient := node.grad * clipScale
			first[pointer] = beta1*first[pointer] + (1-beta1)*gradient
			second[pointer] = beta2*second[pointer] + (1-beta2)*gradient*gradient
			mhat := first[pointer] / bias1
			vhat := second[pointer] / bias2
			// Decoupled decay: it is not accumulated in Adam's moments.
			*pointer *= 1 - rate*weightDecay
			*pointer -= rate * mhat / (math.Sqrt(vhat) + epsilon)
		}
		if step == 1 || step%100 == 0 || step == steps {
			fmt.Printf("AdamW step %d/%d loss %.4f grad_norm %.4f\n", step, steps, loss.value, globalNorm)
		}
	}
}
