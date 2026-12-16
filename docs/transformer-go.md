# Componentes del Transformer en Go

El núcleo de Argentum/IA-GO implementa sin dependencias externas:

- Atención causal multi-cabeza con GQA opcional y KV cache.
- Embeddings de token más embeddings posicionales sinusoidales; RoPE en Q/K.
- RMSNorm Pre-Norm con parámetros entrenables.
- FFN SwiGLU con conexiones residuales.
- Retropropagación completa mediante autodiferenciación reverse-mode, incluyendo atención, proyecciones, normalizaciones, embeddings y FFN.
- AdamW con momentos, corrección de sesgo, clipping global y weight decay desacoplado.
- Tokenizador BPE propio byte-level, entrenado desde el corpus y serializado dentro del checkpoint.

## Entrenar desde cero

```powershell
go run . train-transformer -data data/es_demo.txt -model transformer.gob -dim 64 -heads 4 -kv-heads 2 -layers 2 -intermediate 256 -steps 1000 -seq 64 -lr 0.001 -bpe-vocab 512 -seed 42
```

El BPE se aprende únicamente sobre el segmento de entrenamiento (90% inicial); la evaluación usa el segmento reservado. El vocabulario base cubre todos los bytes, por lo que caracteres no vistos durante el aprendizaje BPE siguen siendo codificables sin pérdida.

## Notas técnicas

- La máscara causal se aplica en el recorrido secuencial: cada posición consulta únicamente claves y valores pasados y presentes.
- El entrenamiento usa teacher forcing y entropía cruzada de siguiente token.
- El grafo de autodiferenciación ejecuta reverse-mode AD. Es apropiado para prototipos pequeños, pero consume memoria; comenzar con dimensiones y contextos modestos.
- La configuración exige que `Dim` sea divisible por `Heads` y que `Heads` sea divisible por `KVHeads`. Si se omite `KVHeads`, se usa atención MHA (`KVHeads = Heads`).
- La generación calcula softmax restando el máximo antes de aplicar temperatura y rechaza logits no finitos para evitar distribuciones corruptas.
- El decaimiento AdamW se aplica de forma desacoplada a los parámetros que participan en cada paso.
- El checkpoint guarda pesos y vocabulario BPE para que generación y tokenización compartan el mismo mapeo. Antes de guardarlo o cargarlo se validan dimensiones, reglas BPE y valores finitos; el guardado escribe primero un temporal sincronizado y luego reemplaza el archivo de destino.

## Verificación

```powershell
go test ./...
go vet ./...
go build .
```
