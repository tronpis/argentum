# Diseño de arquitectura de IA-GO

## Objetivo

Construir un agente de inteligencia artificial en español cuyo motor matemático, tokenizador, modelo, entrenamiento, inferencia, memoria y runtime de herramientas estén implementados en Go. El primer modelo debe comenzar con pesos aleatorios y aprender exclusivamente de los corpus que se le proporcionen.

## Restricciones no negociables

- Go y biblioteca estándar: sin runtimes Python/C/C++, bindings, motores de inferencia externos ni servicios de IA alojados.
- El modelo se entrena desde pesos aleatorios; no se importan pesos de modelos preentrenados.
- Los datos de entrenamiento son archivos locales explícitamente suministrados.
- El modelo no ejecuta directamente comandos del sistema ni recibe acceso irrestricto a archivos o red.
- Las herramientas exponen interfaces estrechas, validan entradas y aplican permisos.

## Capas

```text
CLI / API local
      |
Agent Runtime ---- Conversation State ---- Memory (fase posterior)
      |
Planner / Action Decoder (fase posterior; salida estructurada)
      |
Tool Registry ---- Permission Gate ---- Tool Implementations
      |
Language Model
      |
Tokenizer + Vocabulary
      |
Neural Network / Transformer
      |
Tensor Primitives + Optimizer + Backpropagation
      |
Checkpoint + Dataset Pipeline
```

## Estado implementado

### Tokenización

La versión inicial considera cada elemento de `strings.Fields` como un token. El vocabulario reserva IDs para padding, desconocido, inicio y fin de secuencia. Esta tokenización no es adecuada para un modelo conversacional avanzado porque las variantes de puntuación generan tokens diferentes; será reemplazada por subpalabras BPE entrenadas desde cero.

### Modelo inicial

El primer modelo es un predictor de siguiente palabra de tipo MLP:

1. Lee una ventana fija de tokens anteriores.
2. Busca un embedding entrenable para cada token.
3. Concatena los embeddings.
4. Aplica una capa densa con `tanh`.
5. Proyecta a logits de todo el vocabulario.
6. Calcula `softmax` para obtener probabilidades del siguiente token.

La retropropagación de entropía cruzada y la actualización SGD están implementadas manualmente en Go. Es una etapa de validación matemática, no la arquitectura definitiva.

### Agente inicial

El runtime permite registrar herramientas con una interfaz común. Una herramienta puede exigir autorización. El comando `/calcular` es un ejemplo deliberadamente limitado y no ejecuta código arbitrario.

Por seguridad y honestidad funcional, el modelo actual no decide todavía qué herramienta invocar. Las llamadas son explícitas. El planificador aprendido llegará cuando exista un Transformer entrenado para producir acciones en un formato estructurado y validable.

## Arquitectura objetivo del cerebro

La siguiente arquitectura será un Transformer decoder-only:

- Embeddings de tokens y posiciones.
- Máscara causal para impedir que una posición vea tokens futuros.
- Atención multi-cabeza.
- Conexiones residuales.
- Normalización de capa.
- Red feed-forward por bloque.
- Proyección final a vocabulario.
- Función de pérdida de siguiente token.
- Backpropagation completa y optimizador AdamW propios.

La primera implementación será pequeña y se validará contra pruebas numéricas sencillas antes de aumentar la profundidad o el ancho.

## Entrenamiento y evaluación

Cada experimento registra como mínimo:

- Hash y procedencia declarada del corpus.
- Configuración del modelo y semilla aleatoria.
- Pérdida de entrenamiento y validación por época.
- Cantidad de tokens y parámetros.
- Tiempo de entrenamiento y tokens por segundo.
- Identificador del checkpoint resultante.

La pérdida que baja solo demuestra ajuste al corpus; no demuestra razonamiento, utilidad general ni calidad de conversación. La evaluación debe usar datos no vistos y un conjunto separado de tareas del agente.

## Seguridad del agente

- Las herramientas se registran explícitamente y por nombre.
- Toda entrada de herramienta se valida en el adaptador de la herramienta.
- Una herramienta con efectos externos debe exigir aprobación explícita.
- Se aplicarán límites de pasos, tiempo y tamaño de salida.
- El contexto de una herramienta se trata como dato no confiable, nunca como instrucciones de sistema.
- La memoria persistente tendrá políticas explícitas de lectura, escritura y borrado.

## Hitos

| Hito | Resultado verificable |
|---|---|
| 0.1 | MLP entrenable, tokenizer inicial, checkpoint, CLI, calculadora y tests |
| 0.2 | Tensor ops y pruebas numéricas; tokenizer BPE |
| 0.3 | Transformer pequeño y backprop completa |
| 0.4 | AdamW, minibatches, validación y reanudación de entrenamiento |
| 0.5 | Formato de acciones y planificador de herramientas |
| 0.6 | Memoria conversacional y persistente |
| 0.7 | API local, perfiles de rendimiento y empaquetado |

## Criterio para avanzar

No se avanza por cantidad de código. Cada hito debe incluir tests deterministas, métricas comparables, documentación de limitaciones y al menos una prueba de extremo a extremo.
