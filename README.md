# Argentum / IA-GO

Argentum e IA-GO ahora forman **un único proyecto**: un modelo de lenguaje autoregresivo y un runtime de agente, escritos desde cero en Go y usando únicamente la biblioteca estándar. No necesita Python, CUDA, Ollama, llama.cpp ni servicios externos.

El cerebro principal incluye una RNN `tanh` por bytes y un Transformer decoder-only con atención causal, GQA, RoPE, RMSNorm, SwiGLU, KV cache y retropropagación completa. IA-GO aporta el runtime de agente, la calculadora con permisos, un MLP experimental, primitivas tensoriales, tokenizer de palabras y checkpoint de esa ruta experimental. El chat integrado utiliza el Transformer entrenado, no pesos preentrenados.

## Requisitos

- Go 1.22 o posterior.
- Un archivo de texto como corpus.

## Uso rápido

```bash
# Entrena y guarda los pesos
go run . train \
  -data corpus.txt \
  -model argentum.gob \
  -hidden 128 \
  -steps 5000 \
  -seq 64 \
  -lr 0.05 \
  -rope-base 10000

# Genera texto a partir de un prompt
go run . generate \
  -model argentum.gob \
  -prompt "Érase una vez " \
  -length 300 \
  -temperature 0.8

# Inspecciona la tokenización de un texto
go run . tokenize -text "Hola, mundo 🌎"

# Obtén el embedding de un texto y tokens cercanos
go run . embed -model argentum.gob -text "Hola mundo" -nearest 5
```

También se puede compilar como binario:

```bash
go build -o argentum .
./argentum train -data corpus.txt -model argentum.gob
./argentum generate -model argentum.gob -prompt "Hola "
```

## Agente IA-GO integrado

El runtime de agente vive en `internal/agent` y recibe el `TransformerLM` como cerebro. Las llamadas a herramientas se realizan mediante comandos explícitos; el modelo no puede ejecutar herramientas simplemente generando texto. Las herramientas con efectos secundarios pueden exigir aprobación mediante `RequiresApproval` y `Approve`.

Para probar el agente, entrená primero un Transformer desde cero y después abrí el chat:

```bash
go run . train-transformer \\
  -data data/es_demo.txt \\
  -model transformer.gob \\
  -dim 32 -heads 4 -kv-heads 2 -layers 1 \\
  -intermediate 64 -steps 100 -seq 32 -lr 0.001 -seed 42

go run . chat -model transformer.gob
```

Dentro del chat podés usar `/calcular (12 + 8) * 3` o `/salir`. El corpus de demostración sirve para verificar el circuito, no para obtener respuestas de calidad. Para mejorar la conversación hacen falta datos autorizados, variados y mucho más entrenamiento.

### Modo experimental de agente con herramientas generadas

También está disponible el comando experimental `agent`, que permite al Transformer proponer una directiva JSON para una herramienta registrada. La integración actual incluye solamente una calculadora aritmética, con límites de entrada, salida, argumentos y cantidad de llamadas. Las herramientas con efectos externos quedan denegadas por defecto y requieren aprobación explícita.

```bash
go run . agent -model transformer.gob -prompt "¿Cuánto es (12 + 8) * 3?"
```

Este modo no convierte al modelo en un agente general fiable: el Transformer se entrena actualmente para predecir el siguiente token, no para seguir instrucciones. La capa de ejecución valida las directivas y limita recursos, pero la calidad de las decisiones depende del entrenamiento del modelo. El modo `chat` con comandos explícitos sigue disponible y separado.

La implementación MLP de IA-GO se conserva como experimento separado en `internal/model`; no reemplaza al Transformer principal. Las primitivas tensoriales están en `internal/tensor` y podrán reutilizarse al ampliar el motor.

## Diseño

- **Tokenización:** `Tokenizer` byte-level explícito (`argentum-byte-v1`), con vocabulario fijo de 256 tokens, round-trip UTF-8 y persistencia junto con el modelo.
- **Modelo:** RNN `tanh` con matrices de entrada, recurrente y de salida.
- **Embeddings:** matriz aprendible token→vector; `TextEmbedding` hace mean pooling y permite similitud coseno.
- **Posición:** `RotaryEmbedding` (RoPE) rota pares de dimensiones según la posición, con aplicación inversa para BPTT.
- **Atención:** `MaskedSelfAttention` aplica máscara causal, GQA configurable y RoPE sobre Q/K.
- **KV Cache:** `Append` procesa un token nuevo sin recalcular el prefijo completo.
- **Estabilidad:** RMSNorm Pre-Norm normaliza la entrada de cada subcapa y una conexión residual conserva el flujo `x + subcapa(x)`.
- **FFN:** `SwiGLU` aplica SiLU sobre una compuerta, mezcla características dentro de cada token y proyecta de vuelta a `Dim`.
- **Bloque:** `TransformerBlock` encadena atención causal → residual → RMSNorm → SwiGLU → residual.
- **Stack:** `TransformerStack` permite apilar N bloques y aplica RMSNorm final con un KV Cache por capa.
- **LM completo:** `TransformerLM` conecta embeddings, stack y cabeza de logits atada para inferencia causal.
- **Objetivo:** entropía cruzada para predecir el byte siguiente.
- **Optimización:** Adam con clipping por norma global, más estable que SGD simple.
- **Validación:** reserva automáticamente el 10% final del corpus y muestra `validation loss`.
- **Reproducibilidad:** `-seed` controla la inicialización y el muestreo de ventanas.
- **Formato:** los pesos se guardan con `encoding/gob`.

El entrenamiento corrige causalmente el objetivo para predecir el token siguiente, usa ventanas aleatorias del corpus y reinicia el estado oculto en cada ventana. Un corpus pequeño puede memorizarse con pocos pasos; para texto coherente hace falta más datos y más entrenamiento. La temperatura baja hace la salida más determinista, mientras que una temperatura alta aumenta la variedad.

El tokenizer trabaja a nivel de byte, una elección robusta para un modelo pequeño: no hay tokens desconocidos y cualquier texto UTF-8 puede reconstruirse exactamente. El comando `tokenize` muestra los IDs, la representación hexadecimal y el texto reconstruido.

Cada fila de `Embeddings` se actualiza durante BPTT. Por eso el comando `embed` permite inspeccionar la representación vectorial que el modelo aprendió para un texto y consultar tokens con mayor similitud coseno.

RoPE se aplica al estado oculto en cada posición durante entrenamiento y generación. La base de frecuencias se puede ajustar con `-rope-base`; `10000` es el valor estándar. RoPE conserva la información relativa del orden mediante rotaciones suaves y evita añadir una tabla de posiciones fija.

El módulo `MaskedSelfAttention` está disponible para la ruta Transformer: con `Heads=8` y `KVHeads=2`, por ejemplo, cuatro cabezas de consulta comparten cada grupo de claves y valores (GQA), reduciendo memoria del KV Cache. `Forward` procesa una secuencia con máscara causal; `Append` mantiene un cache incremental para decodificación autoregresiva. La implementación deja MLA como una optimización posterior: primero proyecta Q/K/V completos y luego puede sustituirse por una proyección latente sin cambiar la interfaz del cache.

La capa aplica RMSNorm antes de proyectar Q/K/V (Pre-Norm) y devuelve la suma residual de la entrada con la salida de atención. Esto permite apilar subcapas sin perder el camino de gradiente y mantiene estable la escala de activaciones.

`SwiGLU` no mezcla tokens entre sí: recibe un vector por token, expande su dimensión, aplica `SiLU(W_gate x) * (W_up x)` y lo proyecta con `W_down`. `TransformerBlock` aplica esta FFN después de la atención y conserva el KV Cache para la ruta incremental.

Para construir una arquitectura profunda:

```go
stack, _ := NewTransformerStack(12, AttentionConfig{
    Dim: 512, Heads: 8, KVHeads: 2, RoPE: NewRotaryEmbedding(10000),
}, 2048, 42)
outputs := stack.Forward(sequence)
cache := stack.NewCache()
next := stack.Append(cache, tokenEmbedding, position)
```

Cada capa mantiene su propio cache de claves y valores; la ruta incremental solo calcula el token nuevo en todas las capas y conserva el contexto anterior.

`TransformerLM` ofrece una API de extremo a extremo: convierte tokens en embeddings, ejecuta el stack, calcula logits mediante weight tying con la matriz de embeddings y genera texto reutilizando el KV Cache. Sus parámetros se pueden crear así:

```go
lm, _ := NewTransformerLM(AttentionConfig{
    Dim: 256, Heads: 8, KVHeads: 2, RoPE: NewRotaryEmbedding(10000),
}, 6, 1024, 42)
texto := lm.Generate("Hola ", 100, 0.8, 42)
```

También se puede entrenar desde la CLI:

```bash
go run . train-transformer \
  -data corpus.txt \
  -model transformer.gob \
  -dim 64 -heads 4 -kv-heads 2 -layers 2 \
  -intermediate 256 -steps 1000 -seq 64 -lr 0.001 -seed 42

go run . generate-transformer \
  -model transformer.gob -prompt "Hola " -length 100
```

La ruta `train-transformer` usa teacher forcing, autodiferenciación reversa y Adam para actualizar embeddings atados, proyecciones Q/K/V/O, RoPE, RMSNorm, conexiones residuales y las tres matrices de SwiGLU en todas las capas del stack.

### Transformer-MoE entrenable

La Fase 1 agrega una variante opt-in que sustituye la FFN densa por expertos `SwiGLU` locales, manteniendo la atención causal, los residuales, RoPE y el KV cache:

```go
moe := MoEConfig{
    NumExperts: 4, ExpertsPerToken: 2, ModelDim: 256,
    ExpertHiddenDim: 1024, CapacityFactor: 1.25, NumShards: 1,
}
lm, err := NewTransformerLMWithMoE(
    AttentionConfig{Dim: 256, Heads: 8, KVHeads: 2, RoPE: NewRotaryEmbedding(10000)},
    6, 1024, moe, 42,
)
lm.MoELoadBalanceLossWeight = 0.01
lm.MoERouterZLossWeight = 0.001
lm.TrainFull(corpus, 1000, 64, 0.001, 42)
```

`TrainFull` propaga gradientes por RMSNorm, router, softmax de los expertos seleccionados y las tres matrices de cada experto activo. La selección top-k es discreta durante cada forward; los scores y pesos softmax dentro del conjunto seleccionado sí son diferenciables. La pérdida auxiliar usa `N * sum(load_i * mean_probability_i)` y se suma al objetivo con `MoELoadBalanceLossWeight`; el `router z-loss`, configurable con `MoERouterZLossWeight`, penaliza logits globales demasiado grandes. Esta primera integración es local (`NumShards=1`); el runtime RPC distribuido queda como la siguiente capa para entrenar expertos repartidos entre workers.

### Checkpoints distribuidos por shard

La Fase 2 añade persistencia particionada para modelos Transformer-MoE:

```go
if err := SaveDistributedMoECheckpoint("checkpoints/step-000100", lm); err != nil {
    panic(err)
}
restored, manifest, err := LoadDistributedMoECheckpoint("checkpoints/step-000100")
```

El directorio contiene `manifest.json`, `model.gob` y un `shard-XXXX.gob` por shard. El modelo base guarda embeddings, atención, normas y router sin duplicar las matrices expertas; cada shard guarda solamente los expertos que le corresponden. El manifest incluye versión, geometría y SHA-256 de cada archivo. La escritura se realiza en un directorio temporal y se instala atómicamente; la carga verifica todos los checksums antes de reconstruir y validar el modelo.

## Desarrollo

```bash
gofmt -w main.go
go test ./...
go vet ./...
```

En Linux puedes ejecutar la validación completa y generar el binario con un solo comando:

```bash
./build.sh
./dist/argentum
```

El script ejecuta tests normales, `go vet`, el race detector y finalmente compila `dist/argentum`.

## Licencia

Consulta [LICENSE](LICENSE).


## Motor Transformer y tokenización

Ver [docs/transformer-go.md](docs/transformer-go.md) para los detalles de atención causal, embeddings posicionales, RMSNorm, SwiGLU, backpropagation completa, AdamW y BPE propio.

## Runtime MoE distribuido

Argentum incluye un runtime Mixture-of-Experts (MoE) con routing `top-k`, capacity factor, balanceo de carga, expertos distribuidos por shard y dispatch/combine tipo All-to-All. `LocalTransport` permite probarlo en un proceso; `RPCTransport` conecta workers reales por TCP mediante `net/rpc`. Ambos transportes respetan la cancelación del `context.Context` para detener un forward cuando el coordinador cancela la operación.

La configuración física de referencia para una arquitectura de aproximadamente 10T parámetros está disponible con:

```go
config := New10TMoEConfig()
transport, _ := DialRPCShards(shardAddresses)
runtime, _ := NewRemoteMoERuntime(config, 42, transport)
```

El coordinador remoto no reserva los expertos. Cada worker materializa únicamente los parámetros de su shard:

```go
listener, _ := net.Listen("tcp", ":9001")
shard := NewExpertShard(0, config, 42)
go ServeExpertShard(listener, shard)

transport, _ := DialRPCShards(map[int]string{0: "worker-0:9001"})
runtime.Transport = transport
outputs, balanceLoss, _ := runtime.Forward(ctx, tokenVectors)
defer transport.Close()
```

`New10TMoEConfig` calcula 9.999.992.487.936 parámetros en los expertos SwiGLU, antes de router, atención y normas, y reserva un presupuesto total de 10.000.000.000.000. `NewLocalMoERuntime` es solo para configuraciones pequeñas; para 10T se debe usar `NewRemoteMoERuntime` y arrancar un worker real por shard.

El conteo de memoria se puede consultar por worker con `config.ExpertsInShard(shard)` y `config.ParametersForShard(shard)`. A diferencia de un cálculo basado únicamente en `ceil`, estos métodos cuentan exactamente los expertos asignados por `ShardForExpert`, de modo que la suma de todos los shards coincide con `ExpertParameterCount()`.

`MoERuntime.Forward` valida que cada token tenga exactamente `ModelDim` valores antes del routing. Esto evita aceptar silenciosamente vectores truncados y detectar errores de integración antes de enviar datos por la red.

El router usa un desempate estable por ID de experto cuando dos scores son iguales, lo que mejora la reproducibilidad entre ejecuciones. Además, el forward rechaza valores `NaN` o infinitos en las activaciones antes de calcular logits, probabilidades o balance loss.

Para una implementación física de 10T se necesitan muchos nodos, almacenamiento distribuido, checkpoints particionados y un backend de comunicación de alto rendimiento; el transporte RPC incluido es funcional y sirve como baseline, pero para producción conviene sustituirlo por NCCL/RDMA.

`RPCTransport.Close()` cierra las conexiones TCP de todos los shards y debe llamarse cuando termina el coordinador para liberar sockets y recursos de red.

Para apagar workers de forma controlada, usa `ServeExpertShardContext(ctx, listener, shard)`: al cancelar `ctx`, el listener se cierra y la función termina con `context.Canceled`. `ServeExpertShard` sigue disponible como atajo para procesos que deben permanecer activos hasta que el listener sea cerrado externamente.

Antes de iniciar entrenamiento o inferencia distribuida, el coordinador puede comprobar todos los workers y configurar reintentos transitorios:

```go
if err := transport.Health(ctx); err != nil {
    return err
}
transport.RetryLimit = 2
```

`Health` invoca `RPCExpertWorker.Health` en cada shard; `Exchange` reintenta llamadas fallidas hasta `RetryLimit` veces y siempre respeta la cancelación del contexto.

La siguiente capa de entrenamiento distribuido añade `ExpertGradientBatch`, `ExpertShardOptimizer` y `RPCTransport.ApplyGradients`. Cada worker mantiene sus momentos AdamW, aplica clipping por norma global del batch, weight decay y rechaza steps repetidos o gradientes no finitos:

```go
transport.RetryLimit = 2
err := transport.ApplyGradients(ctx, map[int]ExpertGradientBatch{
    shardID: {
        Step: 1,
        Gradients: map[int]DenseExpertGradient{expertID: gradient},
    },
})
```

Esta API ya permite aplicar updates reales a `DenseExpert` remotos. El estado del optimizer también puede persistirse y restaurarse de forma atómica:

```go
if err := SaveMoEOptimizerState("checkpoints/step-000100/optimizer.gob", optimizers); err != nil {
    return err
}
optimizers, err = LoadMoEOptimizerState("checkpoints/step-000100/optimizer.gob", shards)
```

El backward ya puede producir estos batches directamente:

```go
loss, batches, err := lm.BuildMoEGradientBatches(tokens, step)
reduced, err := ReduceExpertGradientBatches(batches, anotherMicrobatch)
err = transport.ApplyGradients(ctx, reduced)
```

`BuildMoEGradientBatches` extrae los gradientes de los expertos activos desde el `adGraph`; `ReduceExpertGradientBatches` suma microbatches sin compartir memoria con sus entradas. La reducción global entre réplicas y la sincronización de router/atención todavía requieren un backend colectivo como siguiente incremento; los updates de expertos y su estado AdamW ya pueden viajar y reanudarse por shard.

La fase siguiente extrae también `RouterGradientBatch` desde el mismo backward. `ReduceRouterGradientBatches` permite sumar gradientes de réplicas sin aliasing y `MoERouterOptimizer` aplica AdamW con clipping global y estado de momentos por capa al router del coordinador:

```go
loss, expertBatches, routerBatch, err := lm.BuildMoEGradientBatchesWithRouter(tokens, step)
routerBatch, err = ReduceRouterGradientBatches(routerBatch, replicaRouterBatch)
err = lm.MoERouterOptimizer.Apply(lm, routerBatch)
```

`TrainDistributedMoEStep` integra esta actualización junto con los updates RPC de expertos. Esto sincroniza gradientes de router cuando el coordinador recibe batches de réplicas; la reducción de attention usa la misma estructura por capa:

```go
loss, expertBatches, routerBatch, attentionBatch, err := lm.BuildMoEGradientBatchesWithAttention(tokens, step)
attentionBatch, err = ReduceAttentionGradientBatches(attentionBatch, replicaAttentionBatch)
err = lm.MoEAttentionOptimizer.Apply(lm, attentionBatch)
```

`MoEAttentionOptimizer` actualiza `WQ`, `WK`, `WV` y `WO` con AdamW, clipping global y momentos separados por capa. La fase de embeddings y RMSNorm añade `EmbeddingRMSNormGradientBatch`, `ReduceEmbeddingRMSNormGradientBatches` y `MoECoreOptimizer`:

```go
loss, experts, router, attention, core, err := lm.BuildMoEGradientBatchesWithCore(tokens, step)
core, err = ReduceEmbeddingRMSNormGradientBatches(core, replicaCoreBatch)
err = lm.MoECoreOptimizer.Apply(lm, core)
```

`MoECoreOptimizer` actualiza la matriz de embeddings atada y las RMSNorm de atención, FFN/MoE y salida final con AdamW, clipping global y momentos separados por parámetro. La matriz de embeddings incluye los gradientes de entrada y de la cabeza de logits atada, acumulados por el backward.

Para coordinar un paso del flujo actualmente implementado puede usarse `TrainDistributedMoEStep`:

```go
loss, err := TrainDistributedMoEStep(ctx, lm, tokens, step, transport)
```

La función valida las dependencias, comprueba la salud de los workers, ejecuta el backward local, agrupa los gradientes de expertos por shard y aplica los updates remotos mediante `RPCTransport`; además actualiza router, attention, embeddings y RMSNorm en el coordinador.

### Backend colectivo automático

`CollectiveServer` y `RPCCollectiveClient` implementan una barrera AllReduce real sobre TCP y `net/rpc`. El servidor espera una contribución de cada coordinador para el mismo `step`, suma expertos, router, attention, embeddings y RMSNorm, y devuelve el batch reducido a todos los participantes. El contexto permite cancelar la espera desde el coordinador.

```go
collective, _ := NewCollectiveServer(worldSize)
listener, _ := net.Listen("tcp", ":9100")
go ServeCollectiveContext(ctx, listener, collective)

client, _ := DialCollective("coordinator-0:9100", rank)
transport.Collective = client
loss, err := TrainDistributedMoEStep(ctx, lm, tokens, step, transport)
```

Cuando `transport.Collective` no es nil, `TrainDistributedMoEStep` entra automáticamente en la barrera antes de aplicar cualquier optimizer, evitando que cada coordinador actualice con gradientes locales distintos. La implementación actual usa un servidor de rendezvous central como baseline funcional; para producción 10T conviene reemplazar el transporte por un backend de collectives con RDMA/NCCL manteniendo el contrato de `CollectiveGradientBundle`.

### Sharding físico de pesos y estado del optimizer

`NewMoEParameterShardPlan` calcula el ownership exacto de cada experto, parámetros, bytes de pesos y bytes de estado AdamW por shard. Para 10T, cada parámetro experto representa 8 bytes de peso y 16 bytes adicionales para los dos momentos AdamW; ningún coordinador necesita reservar el conjunto completo:

```go
plan, _ := NewMoEParameterShardPlan(New10TMoEConfig())
for _, shard := range plan.Shards {
    fmt.Printf("shard %d: %d expertos, %d bytes totales\n", shard.ShardID, shard.ExpertCount, shard.TotalBytes)
}
```

Los pesos ya se guardan en `shard-XXXX.gob`; el estado del optimizer puede persistirse de forma igualmente particionada:

```go
SaveShardedMoEOptimizerState("checkpoints/step-000100/optimizer", optimizers, plan)
optimizers, err := LoadShardedMoEOptimizerState("checkpoints/step-000100/optimizer", shards, plan)
```

La carga valida ownership, geometría, cobertura completa, checksums y compatibilidad con el shard local. Así, cada worker restaura únicamente sus expertos y sus momentos AdamW, evitando un archivo monolítico de optimizer para la escala 10T.

### Pipeline de entrenamiento end-to-end

`DistributedMoETrainer` cierra el ciclo de entrenamiento: recibe varios microbatches por step, ejecuta backward para cada uno, reduce localmente expertos/router/attention/core, entra al AllReduce colectivo si está configurado y recién después aplica los optimizers. Los steps son monotónicos y la cancelación del contexto detiene el pipeline antes del siguiente update.

```go
trainer, _ := NewDistributedMoETrainer(lm, transport)
losses, err := trainer.Train(ctx, [][][]int{
    {tokensA, tokensB}, // step 1: dos microbatches
    {tokensC, tokensD}, // step 2: dos microbatches
})
```

Cada elemento externo representa un step global y cada elemento interno una ventana local. La loss devuelta es el promedio de microbatches por step; los optimizers de expertos remotos, router, attention, embeddings y RMSNorm avanzan con el mismo `step` global.

### Benchmarks de rendimiento y latencia

El archivo `moe_benchmark_test.go` contiene benchmarks reproducibles para extracción de gradientes, round-trip RPC de expertos, round-trip del AllReduce y un step completo del pipeline. Ejecutalos con:

```bash
go test -run '^$' -bench 'Benchmark(MoEBackwardGradientExtraction|RPCExpertRoundTrip|CollectiveAllReduceRoundTrip|DistributedMoEPipelineStep)$' -benchtime=5s -benchmem
```

Los resultados dependen de CPU, Go, tamaño de modelo, red y carga del worker. El benchmark reporta `ns/op`, bytes y allocations por operación; no debe interpretarse el modelo pequeño de prueba como una predicción de throughput 10T. Para comparar cambios, usa la misma máquina, `-count=5` y `benchstat` sobre salidas guardadas.
