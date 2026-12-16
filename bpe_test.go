package main

import "testing"

func TestBPETokenizerRoundTripAndMerges(t *testing.T) {
	text:="banana banana banana — español 🌎"
	tokenizer:=TrainBPETokenizer(text,280)
	if err:=tokenizer.Validate(); err!=nil { t.Fatal(err) }
	ids:=tokenizer.Encode(text)
	if got:=tokenizer.Decode(ids); got!=text { t.Fatalf("round trip: %q != %q",got,text) }
	if len(tokenizer.Vocab)<=256 { t.Fatal("no se aprendieron merges BPE") }
	if len(ids)>=len([]byte(text)) { t.Fatalf("BPE no comprimió el ejemplo: %d tokens",len(ids)) }
}

func TestBPEUnknownBytesRemainLossless(t *testing.T) {
	tokenizer:=TrainBPETokenizer("texto de entrenamiento",270)
	text:="un símbolo nuevo 🧉"
	if got:=tokenizer.Decode(tokenizer.Encode(text)); got!=text { t.Fatalf("texto no reconstruido: %q",got) }
}

func TestTransformerWithBPETraining(t *testing.T) {
	tokenizer:=TrainBPETokenizer("hola mundo hola mundo hola mundo",270)
	model,err:=NewTransformerLMWithTokenizer(AttentionConfig{Dim:4,Heads:2,KVHeads:1,RoPE:NewRotaryEmbedding(10000)},1,8,12,tokenizer)
	if err!=nil { t.Fatal(err) }
	before:=model.Evaluate([]byte("hola mundo hola mundo"),12)
	model.TrainFull([]byte("hola mundo hola mundo hola mundo"),3,12,0.001,13)
	after:=model.Evaluate([]byte("hola mundo hola mundo"),12)
	if after<=0 || before<=0 { t.Fatalf("loss inválida antes=%f después=%f",before,after) }
	path:=t.TempDir()+"/bpe.gob"
	if err:=SaveTransformerLM(path,model); err!=nil { t.Fatal(err) }
	loaded,err:=LoadTransformerLM(path)
	if err!=nil { t.Fatal(err) }
	if got:=loaded.Tokenizer.Decode(loaded.Tokenizer.Encode("hola 🧉")); got!="hola 🧉" { t.Fatalf("BPE no persistió: %q",got) }
}
