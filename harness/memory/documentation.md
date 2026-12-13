# Documentación de estudio

Usa este modo para un `Resume`, apuntes o documentación técnica que se pueda estudiar después. Aplica los [criterios comunes](README.md#criterios-comunes). Consulta las [referencias de redacción y estructura de los PDF](documentation-pdf-reference.md) cuando necesites un ejemplo de apuntes, una explicación visual o un caso de implementación.

| Nivel | Título y organización |
| --- | --- |
| Video | `Curso — Module X: Nombre - Section Y: Nombre — Video Z: Título` cuando se conozca la jerarquía. Conserva el orden de los conceptos, ejemplos y pasos. |
| Sección | `Curso — Module X: Nombre - Section Y: Nombre`. Conecta los temas a medida que aparecen dentro de la sección. |
| Módulo | `Curso — Module X: Nombre`. Mantén la progresión de las secciones y explica las conexiones que ayuden al estudio. |

Usa los nombres y la numeración disponibles. Abre con una explicación breve del problema cuando ayude. Usa encabezados para conceptos con peso propio. `Overview` y los apartados de implementación o evaluación son opcionales. Cierra con `## ✅ Takeaways`.

## Orden, profundidad y voz

- Conserva el orden en que se desarrollan los conceptos. Si `offsets` aparece después del ejemplo de PyTorch, explícalo después de ese ejemplo. Mejora las transiciones y condensa reiteraciones que tengan la misma función.
- Desarrolla el porqué de cada mecanismo y conserva los ejemplos originales que enseñan una distinción, los pasos técnicos importantes y las limitaciones que motivan el tema siguiente. Ajusta la profundidad al material. Una mención breve recibe una aclaración breve. Amplía solo lo necesario para entender el material o cuando el usuario lo solicite.
- Usa párrafos como base y listas para variables, propiedades, comparaciones o etapas concretas. Usa avisos breves como `💡` o `⚠️` cuando faciliten el estudio. Una explicación breve puede reunir definición, variables y flujo bajo el mismo encabezado.
- Escribe en primera persona cuando la documentación se genere a partir de una transcripción. Usa esa voz para explicar acciones técnicas, por ejemplo «Primero convierto el texto en índices. Luego uso esos índices para recuperar los embeddings». Para otros insumos, usa por defecto una voz técnica directa. Mantén el cuerpo autónomo y evita referencias al instructor, a la transcripción o al acto de documentar.

La regla de voz para transcripciones quedó confirmada el 22 de noviembre de 2026 y aplica a la documentación de estudio.

## Implementación, matemáticas y evaluación

- Cuando el material desarrolle código, explica qué objeto se crea, qué representa, qué estructuras y dimensiones recibe, qué transformación realiza y qué devuelve. Describe qué parámetros aprende o actualiza el modelo.
- Incluye fragmentos cortos cuando aclaren una implementación central, una forma de tensor o un objeto de framework. Una fórmula puede acompañar una explicación cuando sea importante para el mecanismo. Explica la función de sus términos.
- En entrenamiento, conserva la relación entre predicción, pérdida, gradientes y actualización. Distingue entrenamiento, validación, prueba e inferencia cuando aparezcan en el material. Para los mecanismos concretos, consulta la [referencia técnica de documentación](documentation-reference.md).

## Takeaways

Usa el recap del material como guía principal. Si no existe, extrae los conceptos y pasos más enfatizados. Conserva su orden general y la terminología importante. Si el material desarrolla una implementación, resume su flujo real, incluidos sus tensores, transformaciones y diferencias entre entrenamiento, evaluación e inferencia cuando sean relevantes.

Un takeaway como «El `DataLoader` agrupa secuencias `SRC` y `TRG` ya tokenizadas, marcadas con `BOS` y `EOS` y rellenadas para formar un batch» sirve cuando esas operaciones explican la implementación estudiada. Cada bullet debe poder vincularse con un punto concreto del material y corresponder a algo ya explicado en el cuerpo.

## Validación antes de entregar

- Comprueba el nivel, el título, el orden y la cobertura de conceptos, ejemplos e implementación importantes.
- Revisa que la profundidad y la estructura respondan a cuánto desarrolla el material cada tema. Quita redundancias y encabezados que abren apartados demasiado pequeños.
- Verifica el flujo de datos, las formas y el vocabulario técnico. Comprueba que el material respalde las afirmaciones y los takeaways.
- Confirma que el cuerpo use la voz correspondiente y se lea de forma autónoma. Entrega Markdown válido y directo, con fórmulas explicadas y bloques de código correctamente delimitados. El pedido puede indicar otro formato.
