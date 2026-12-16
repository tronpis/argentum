package model

import "testing"

func TestTrainingReducesLossAndGenerationWorks(t *testing.T) {
	m, err := New(8, Config{Context: 2, EmbedDim: 8, Hidden: 24}, 7)
	if err != nil {
		t.Fatal(err)
	}
	sequence := []int{2, 4, 5, 6, 4, 5, 6, 3}
	losses, err := m.Train(sequence, 120, 0.03)
	if err != nil {
		t.Fatal(err)
	}
	if losses[len(losses)-1] >= losses[0] {
		t.Fatalf("la pérdida no bajó: inicio %.4f, final %.4f", losses[0], losses[len(losses)-1])
	}
	generated, err := m.Generate([]int{2, 4, 5}, 8, 0.8, 9)
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range generated {
		if id < 0 || id >= m.VocabSize() {
			t.Fatalf("id generado inválido: %d", id)
		}
	}
}

func TestStateRoundTrip(t *testing.T) {
	m, err := New(8, Config{Context: 3, EmbedDim: 4, Hidden: 6}, 2)
	if err != nil {
		t.Fatal(err)
	}
	loaded, err := FromState(m.State())
	if err != nil {
		t.Fatal(err)
	}
	if loaded.VocabSize() != m.VocabSize() {
		t.Fatal("vocabulario distinto")
	}
}
