# Harness del AI Engineer Certificate

El harness le da a Codex un punto de entrada común desde cualquier curso del repositorio. Las instrucciones viven en [AGENTS.md](../AGENTS.md) y el [glosario](../GLOSSARY.md) fija el vocabulario del proyecto.

| Ruta dentro de `harness/` | Contenido | Cuándo leerla |
| --- | --- | --- |
| [`memory/`](memory/README.md) | Convenciones duraderas y guías de generación versionables | Al iniciar una tarea, según el entregable |
| [`context-session/`](context-session/README.md) | Resúmenes de trabajo locales, identificados por conversación | Al retomar la misma conversación o una sesión que el usuario identifica |
| `.codex/skills/` | Skills instaladas del harness | Según la regla de comunicación y las necesidades de contexto |

## Flujo de operación

1. Aplica la [regla de comunicación](#comunicación-con-el-usuario) e identifica el objetivo. Si es una continuación, carga el resumen asociado a la conversación. Para material académico, usa el [selector de modo y nivel](memory/README.md#seleccionar-el-entregable) y abre la guía correspondiente.
2. Localiza el material en el [mapa de cursos y fuentes](memory/course-map.md) cuando necesites ubicar una unidad o un antecedente. Verifica los hechos en los archivos actuales. Usa `Get-ChildItem -LiteralPath` o el índice de Git cuando la ruta tenga espacios o difiera del título académico. Consulta un README análogo del mismo nivel si ayuda a resolver el formato.
3. Si falta contexto necesario para desarrollar el pedido, sigue [Cuando falta contexto](#cuando-falta-contexto).
4. Escribe con el formato y la voz del modo seleccionado. Valida el entregable con el checklist de su guía. Actualiza la sesión cuando haya decisiones, avances o pendientes útiles para retomarla. Incorpora a `memory/` los acuerdos reutilizables con su alcance y procedencia.

## Comunicación con el usuario

Aplica [`i-have-adhd`](.codex/skills/i-have-adhd/SKILL.md) por defecto en las conversaciones del proyecto. Lee su `SKILL.md` una vez al iniciar la conversación y mantén sus criterios en los mensajes de avance y las respuestas. Si el selector requiere invocación explícita, abre y aplica el archivo desde la ruta indicada. Si el usuario pide desactivar el modo, respeta esa preferencia durante la conversación.

- **Al iniciar trabajo con herramientas**, di en una frase qué vas a revisar o cambiar y qué resultado buscás. Cuando haya varias etapas que el usuario necesite seguir, ordénalas en una lista numerada breve.
- **Al informar avances**, indica qué encontraste o completaste, por qué importa y qué parte sigue. Si el plan cambia, explica qué evidencia motivó el cambio. Si das una estimación que ayude al usuario, exprésala en unidades concretas y aclara de qué depende.
- **Al entregar**, abre con el resultado, la respuesta o la acción concreta que el usuario necesita. Explica el porqué con subtítulos cortos cuando el tema lo requiera. Agrupa los puntos relacionados, idealmente hasta cinco por grupo. Conserva el detalle necesario para entender y verificar el resultado. Si queda un pendiente que requiere al usuario, indica una acción concreta y qué permite resolver.
- **En los materiales del certificado**, respeta las guías de documentación de estudio y README académico para el contenido y el formato del archivo.

Ejemplo de avance. «Encontré los dos notebooks del módulo. Ahora comparo sus entradas y salidas para explicar qué cambia entre los modelos.»

Preferencia de comunicación indicada por el usuario el 22 de noviembre de 2026.

## Cuando falta contexto

1. Identifica qué hecho, material, requisito o decisión hace falta y qué parte del pedido depende de eso. Verifica las fuentes disponibles y pertinentes, incluidos los archivos del repositorio y el material indicado por el usuario.
2. Si el vacío sigue abierto, aplica [`grill-with-docs`](.codex/skills/grill-with-docs/SKILL.md). Lee y aplica las dos instrucciones que referencia si el selector requiere una invocación manual. Usa el flujo para obtener los datos, el material o las decisiones pendientes.
3. Continúa las partes que puedan desarrollarse con evidencia. Antes de avanzar en la parte que depende del contexto faltante, obtén la fuente, respuesta o confirmación que la resuelva. Deja constancia de lo resuelto y de lo pendiente en la sesión. Incorpora a la memoria de largo plazo los acuerdos reutilizables en su ubicación canónica.

Regla indicada por el usuario el 22 de noviembre de 2026.

## Archivo histórico

`original_context/` conserva los cuatro originales en su ubicación histórica. El flujo de generación, las plantillas y las referencias técnicas se mantienen en `memory/`. Consulta el archivo únicamente para revisar la procedencia o la evolución de una regla.

## Skills del harness

Consulta esta tabla para aplicar la regla de comunicación o cuando necesites adquirir o validar contexto. Lee el `SKILL.md` aplicable desde la ruta indicada y los recursos a los que remita cuando sean pertinentes. Usa las herramientas instaladas para corroborar hechos y consulta al usuario por decisiones que la evidencia no resuelva.

| Skill | Cuándo aplicarla |
| --- | --- |
| [`i-have-adhd`](.codex/skills/i-have-adhd/SKILL.md) | Por defecto, para comunicar avances y redactar respuestas. Aplica la [regla de comunicación](#comunicación-con-el-usuario). |
| [`grilling`](.codex/skills/grilling/SKILL.md) | Para someter un plan a revisión cuando queden decisiones de diseño por resolver. Ordena las decisiones por dependencias y verifica los hechos antes de preguntar. |
| [`domain-modeling`](.codex/skills/domain-modeling/SKILL.md) | Para precisar términos, contrastarlos con el repositorio y probar sus límites con casos concretos. Actualiza el glosario cuando se acuerde un significado. |
| [`grill-with-docs`](.codex/skills/grill-with-docs/SKILL.md) | Cuando quede un vacío de contexto necesario tras revisar las fuentes, según la [regla del harness](#cuando-falta-contexto), o cuando el usuario solicite una revisión de diseño con acuerdos documentados. Combina las dos skills anteriores. |

La instalación canónica está en `harness/.codex/skills/`. Codex documenta `.agents/skills/` como ruta de descubrimiento del repositorio, por lo que esta integración se activa mediante las referencias a los archivos desde `AGENTS.md`. La lectura y escritura de Markdown forman el flujo de memoria. Funcionan con las herramientas de archivos del agente y sin instalar Node, una base de datos ni un servicio externo.

## Encaje con el repositorio

El [programa del certificado](memory/certificate-curriculum.md) reúne los objetivos y temas de los 13 cursos publicados por Coursera. El [mapa de cursos y fuentes](memory/course-map.md) registra los módulos disponibles, las conexiones entre cursos y las diferencias entre la jerarquía académica y las carpetas. Actualiza la entrada correspondiente cuando se incorpore un curso o módulo, cambie una ruta usada por el harness o aparezca material que cambie la fuente de consulta.

El alcance de memoria por conversación y entre conversaciones sigue el modelo descrito por [LangChain](https://docs.langchain.com/oss/python/concepts/memory). La carga selectiva y los resúmenes de continuidad siguen las prácticas de [ingeniería de contexto de Anthropic](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents). El punto de entrada y la selección por rutas se apoyan en la documentación de [AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md) y [skills de Codex](https://learn.chatgpt.com/docs/build-skills).
