# IA-GO: runtime de agente

IA-GO es la capa de agente que se construye sobre el modelo autoregresivo de Argentum. El motor neuronal, el entrenamiento, la tokenización y el runtime están escritos en Go y usan únicamente la biblioteca estándar.

## Estado de esta integración

Esta primera integración incorpora:

- Un planificador conectado al TransformerLM existente.
- Un registro explícito de herramientas.
- Un protocolo JSON estricto para solicitar herramientas.
- Un límite de llamadas por turno y límites de entrada/salida.
- Una puerta de aprobación que deniega por defecto las herramientas con efectos.
- Una calculadora aritmética acotada, sin eval ni ejecución de comandos.
- Pruebas del registro, del protocolo, de la calculadora y de la autorización.

No se agregaron modelos preentrenados ni llamadas a APIs externas.

## Ejecutar

Primero entrená un Transformer con un corpus propio:

~~~bash
go run . train-transformer -data corpus.txt -model transformer.gob -dim 32 -heads 4 -kv-heads 2 -layers 1 -intermediate 64 -steps 1000 -seq 32
~~~

Después iniciá el agente:

~~~bash
go run . agent -model transformer.gob -prompt "¿Cuánto es (12 + 8) * 3?"
~~~

## Protocolo de herramientas

El planificador puede solicitar una herramienta solo si su primera línea coincide exactamente con:

~~~text
IA-GO-TOOL {"tool":"calculator","arguments":{"expression":"(12 + 8) * 3"}}
~~~

El runtime valida el JSON, comprueba que la herramienta esté registrada y verifica permisos antes de ejecutarla. El resultado se agrega al contexto para que el modelo redacte una respuesta.

Las herramientas con efectos externos requieren una función de aprobación explícita. Si no existe aprobación, se deniegan.

## Limitaciones actuales

- El entrenamiento actual es de predicción del siguiente byte; no equivale a ajuste de instrucciones ni garantiza que el modelo emita directivas válidas.
- La única herramienta incluida es una calculadora sin efectos externos.
- No existe todavía memoria persistente, navegación web, acceso a archivos ni ejecución de comandos.
- El runtime limita la cantidad de llamadas y el tamaño de los mensajes; todavía falta incorporar cancelación cooperativa dentro del cálculo neuronal.
- Un modelo pequeño entrenado con un corpus pequeño probablemente no se comporte como un asistente competente. Para que aprenda a planificar herramientas habrá que preparar un corpus de demostraciones y evaluar con casos no vistos.

## Próximos hitos

1. Entrenamiento con ejemplos de conversación y acciones estructuradas.
2. Memoria local con almacenamiento, consulta y borrado explícitos.
3. Herramientas de lectura de archivos limitadas a directorios autorizados.
4. Aprobación interactiva y registro auditable de acciones.
5. Evaluación de seguridad y calidad del agente.
