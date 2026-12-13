# README académico

Identifica el nivel solicitado y, si vas a escribir en el repositorio, verifica su carpeta. Aplica los [criterios comunes](README.md#criterios-comunes). Usa una voz técnica e instructiva con formulaciones impersonales. Explica qué hace cada mecanismo, cómo funciona y por qué importa para la unidad.

## Estructura por nivel

| Nivel | Título y secciones habituales | Qué explica |
| --- | --- | --- |
| Sección | `# Título de la sección`, `📘 Overview`, `🧩 Main Concepts`, `✅ Takeaways` | El problema concreto, los mecanismos principales y su papel dentro del módulo. |
| Módulo | `# 🧠 Module X — Nombre`, nombre del curso debajo, `📘 Overview`, `🧩 Topics and Concepts`, `✅ Takeaways` | El propósito del módulo, sus grupos de conceptos y cómo se relacionan. |
| Curso | `# Título del curso`, `📘 Overview`, `🧭 Course Learning Path`, `🧩 Modules`, `🔗 How the Concepts Connect` cuando aporte valor, `✅ Course Outcomes` | La capacidad que desarrolla el curso, su audiencia, la progresión entre módulos y lo que se puede comprender o construir al final. |

Usa el título académico informado y adapta la estructura a la unidad. En el overview, sitúa el problema y muestra las conexiones principales sin repetir el desarrollo. Bajo `## 🧩 Topics and Concepts` o su equivalente, usa `### 🔹 Nombre del tema` donde ayude a navegar. Un README de curso presenta cada módulo por su contribución a la trayectoria de aprendizaje, sin reproducir su README.

## Referencias del repositorio

- Para una **sección** de conceptos e implementación, consulta [Course 8, Módulo 1, sección N-Gram Model](<../../Course 8 - Gen AI Foundational Models for NLP  & Language Understanding/Module 1 - Fundamentals of Language Understanding/N-Gram Model/README.md>). El README desarrolla la relación entre contexto, orden y predicción y concentra la práctica en un apartado.
- Para un **módulo** de conceptos, consulta [Course 5, Módulo 4](<../../Course 5 - Deep Learing with PyTorch/Module 4 - Deep NNs/README.md>). Para un módulo de proyecto, [Course 6, Módulo 3](<../../Course 6 - AI Capstone Project with Deep Learning/Module 3 - Vision Transformers Integration/README.md>) muestra cómo explicar qué demuestra cada lab y cómo se comparan sus resultados.
- Para un **curso**, consulta [Course 6](<../../Course 6 - AI Capstone Project with Deep Learning/README.md>) como ejemplo de progresión desde la preparación de datos hasta la comparación de modelos. Para comprobar la cobertura de cierres y proyectos, cruza el README con las carpetas del [mapa de cursos](course-map.md).

La revisión de los ocho cursos mostró variantes históricas de encabezados, títulos y profundidad. Usa estos ejemplos para decidir qué información incluir en cada nivel y aplica la estructura de esta guía al material nuevo.

## Síntesis y profundidad

- Identifica los conceptos principales y agrupa los que explican la misma idea. Reorganiza el detalle cuando mejore la lectura. Los apartados de un módulo pueden leerse de forma independiente y el overview explica cómo se relacionan.
- Preserva mecanismos, términos y trade-offs relevantes dentro del apartado correspondiente. Conserva un ejemplo o una fórmula cuando ayude a entender una idea central. Si incluyes una fórmula, acompáñala con una explicación en prosa.
- Usa `## 🛠️ Practical Implementation` cuando la implementación sea central. Explica qué demuestra la práctica desde lo conceptual. Un lab puede aportar evidencia para un README general. El paso a paso pertenece a encargos enfocados en el lab.
- Incluye código breve cuando una implementación o un objeto del framework sea central y el fragmento aporte claridad. Por ejemplo, `nn.ModuleList` registra una cantidad variable de capas construidas a partir de una lista de tamaños. Si el objeto solo apoya otro concepto, basta con explicar su papel.

## Entrega y validación

- Empieza con un único H1. Usa H2 para secciones principales y H3 para subtemas. Conserva emojis en los encabezados principales y usa código en línea para objetos, funciones, variables y parámetros. Verifica que los bloques de código estén cerrados.
- Devuelve únicamente el README cuando ese sea el entregable en el chat. Presenta Markdown directo, con contenido autónomo y completo. Incluye citas cuando el usuario las solicite.
- Cierra los README de sección y módulo con takeaways específicos que nombren el concepto y expliquen su efecto. Por ejemplo, «**Dropout** desactiva aleatoriamente parte de las unidades durante el entrenamiento y reduce la dependencia de activaciones concretas». En el nivel curso, expresa los resultados que la secuencia de módulos permite comprender o construir.
- Revisa que el nivel, la voz y el estilo coincidan con el encargo. Verifica los hechos contra el material, comprueba que todos los conceptos principales estén representados y elimina repeticiones, marcadores de posición y detalle que no ayude a comprender la unidad.

La voz técnica e instructiva para README quedó confirmada el 22 de noviembre de 2026.
