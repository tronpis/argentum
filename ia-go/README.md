# IA-GO

IA-GO es un proyecto experimental para construir una inteligencia artificial orientada a agentes, en español y escrita íntegramente en Go.

**Restricción de implementación:** el repositorio no usa Python, C, C++, CUDA, Ollama, llama.cpp, servicios externos ni dependencias Go de terceros. Por ahora utiliza exclusivamente la biblioteca estándar de Go.

> Estado: prototipo fundacional. El modelo actual es una pequeña red neuronal MLP de predicción de siguiente palabra. No es todavía un Transformer ni un agente autónomo de propósito general.

## Qué incluye hoy

- Tokenizador de palabras y vocabulario construido desde el corpus.
- Embeddings aprendidos.
- Red neuronal MLP con una capa oculta `tanh` y salida `softmax`.
- Retropropagación y descenso por gradiente implementados manualmente en Go.
- Primitivas tensoriales propias: multiplicación matricial, suma, `tanh` y `softmax`.
- Generación autoregresiva de tokens.
- Checkpoint local que guarda vocabulario y pesos.
- Runtime de agente con registro de herramientas y control de permisos.
- Herramienta aritmética aislada y limitada (`/calcular`).
- Pruebas automáticas para entrenamiento, checkpoint, tokenizer, cálculo y permisos.

## Requisitos

- Go 1.23 o posterior.
- No requiere instalar paquetes externos.

## Entrenar desde cero

Desde la raíz del repositorio:

```bash
go run ./cmd/iago train -data data/es_demo.txt -out models/iago.gob -epochs 80
```

El proceso crea un vocabulario a partir del texto y aleatoriza los pesos. No importa ni descarga un modelo preentrenado.

Para entrenar con tu propio corpus, prepará un archivo UTF-8 `.txt` con texto en español y ejecutá:

```bash
go run ./cmd/iago train -data corpus_es.txt -out models/iago.gob -epochs 100
```

El prototipo usa `strings.Fields`: cada palabra separada por espacios es un token. Por eso, `casa` y `casa.` son tokens distintos. El corpus de demostración es pequeño y sirve para verificar el circuito técnico, no para obtener conversación de calidad.

## Ejecutar en Windows

Primero compilá el programa (requiere Go instalado). En PowerShell, desde la carpeta del proyecto:

```powershell
.\build.ps1
```

Entrená el primer checkpoint y después iniciá el chat:

```powershell
.\dist\iago.exe train -data data\es_demo.txt -out models\iago.gob -epochs 80
.\dist\iago.exe chat -model models\iago.gob
```

El ejecutable y los checkpoints se generan localmente y están excluidos del control de versiones.

## Conversar

```bash
go run ./cmd/iago chat -model models/iago.gob
```

Comandos disponibles:

```text
/calcular (12 + 8) * 3
/salir
```

La calculadora evalúa únicamente operaciones aritméticas básicas. No interpreta código ni ejecuta comandos del sistema.

## Comprobar el proyecto

```bash
go test ./...
go vet ./...
```

## Arquitectura actual

```text
cmd/iago             CLI de entrenamiento y conversación
internal/tokenizer   vocabulario y codificación
internal/model       embeddings, MLP, backpropagation e inferencia
internal/tensor      primitivas tensoriales multidimensionales
internal/checkpoint  persistencia local de pesos y vocabulario
internal/agent       runtime de herramientas y permisos
internal/tools       herramientas integradas
 data                corpus de demostración
```

El diseño completo y los límites de seguridad están documentados en [`docs/architecture.md`](docs/architecture.md).

## Próximas etapas

1. **Motor tensorial:** ampliar las primitivas actuales con operaciones por lotes, broadcasting, inicializadores, gradientes automáticos/manuales y pruebas numéricas.
2. **Tokenizer mejorado:** normalización configurable y subpalabras (BPE) entrenadas desde el corpus.
3. **Transformer decoder-only:** atención causal multi-cabeza, normalización, MLP por bloque, embeddings posicionales y retropropagación.
4. **Entrenamiento serio:** minibatches, AdamW, scheduler, checkpoints reanudables, validación, métricas y mezcla de corpus.
5. **Agente:** formato estructurado de acciones, planificador aprendido, ejecución de herramientas en sandbox, permisos por herramienta, límites de pasos y trazabilidad.
6. **Memoria:** memoria de conversación y memoria persistente con políticas de lectura/escritura.
7. **Rendimiento:** profiling, paralelismo CPU seguro y formatos compactos de pesos, todo implementado en Go.

## Principios de diseño

- **Go puro:** toda la lógica matemática y de IA se implementa en Go; ninguna llamada oculta a runtimes escritos en otros lenguajes.
- **Modelo propio:** el entrenamiento empieza con pesos aleatorios y datos locales.
- **Permisos explícitos:** el modelo no obtiene acceso general al sistema operativo.
- **Medición antes que promesas:** cada etapa debe tener tests y métricas reproducibles.
- **Pequeño primero:** validar cada pieza antes de aumentar los parámetros o el coste de entrenamiento.
