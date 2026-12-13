# Memoria de largo plazo

## Seleccionar el entregable

| Tarea | Guía |
| --- | --- |
| `Resume`, apuntes, documentación o explicación detallada para estudiar | [Documentación de estudio](documentation.md) a nivel de video, sección o módulo |
| `README`, `README.md` o síntesis para GitHub | [README académico](readme-generation.md) a nivel de sección, módulo o curso |

1. Selecciona el modo por el resultado pedido. Un transcript, una lectura, un lab, un notebook, un resumen o los apuntes de una unidad pueden servir para ambos modos. Si el usuario pide ambos, aplica cada guía por separado.
2. Identifica el nivel y conserva los títulos de curso, módulo, sección o video que facilite el usuario. Usa solo la jerarquía disponible. Verifica la carpeta real si vas a escribir en el repositorio.
3. Reúne el material pertinente. Si hace falta localizarlo, consulta el [mapa de cursos y fuentes](course-map.md) y abre la unidad relevante. Si un insumo necesario sigue faltando tras la búsqueda, sigue [Cuando falta contexto](../README.md#cuando-falta-contexto).

El pedido actual gobierna el alcance y el formato. La guía del modo elegido fija sus criterios y los archivos del curso aportan evidencia sobre su contenido y estilo local.

## Elegir la fuente

| Qué se debe verificar | Fuente de consulta |
| --- | --- |
| Orden y alcance de un contenido | Material que indique el usuario, apuntes `Resume..docx` o lectura de la unidad. Para cubrir un módulo, comprueba las carpetas y el material de cada sección. |
| Forma de un README | Guía vigente y un [README de referencia](readme-generation.md#referencias-del-repositorio) del mismo nivel. Usa el formato pedido si el usuario aporta un ejemplo. |
| Implementación de un lab o proyecto | Celdas de código y resultados guardados del `.ipynb`, y scripts que el notebook use. Distingue las consignas, el código implementado y los resultados registrados. |
| Objetivos de un curso o continuidad en el certificado | [Programa del certificado](certificate-curriculum.md) para el alcance oficial. Usa el mapa de cursos para ubicar los apuntes y prácticas locales. |
| Tema visto en otro curso | [Mapa de cursos y fuentes](course-map.md) para localizar el antecedente y [referencia técnica](documentation-reference.md) para elegir el detalle que ayude a explicar el mecanismo. |

Al detectar diferencias entre un README, un apunte y un notebook, usa cada fuente para lo que puede demostrar. Un título de carpeta permite ubicar el material. Para explicar una implementación concreta, verifica la arquitectura, las dimensiones y las métricas en el código y los resultados disponibles.

## Criterios comunes

Escribe para alguien que conoce programación básica. Explica el comportamiento antes de introducir la terminología. Usa el flujo entrada → transformación → salida → relevancia para construir la explicación. Mantén el tono técnico, claro y natural. Evita frases promocionales y explicaciones duplicadas. El cuerpo debe poder leerse por sí solo. Explica los conceptos directamente, sin narrar quién los enseñó ni cómo se presentó el material.

## Actualización

- Incorpora a esta carpeta preferencias declaradas como generales, correcciones con alcance reutilizable y convenciones corroboradas en el repositorio. Una corrección circunscrita a una lección o a una conversación queda en el trabajo o en su resumen de sesión.
- Edita la regla aplicable y registra su procedencia junto a ella, con una ruta, una referencia a una decisión o la fecha y el alcance de una confirmación. Resuelve reglas contradictorias en su ubicación canónica.
- Mantén aquí las guías vigentes y sus referencias de consulta selectiva. Guarda los estados de trabajo y las decisiones pendientes en [`context-session/`](../context-session/README.md).
