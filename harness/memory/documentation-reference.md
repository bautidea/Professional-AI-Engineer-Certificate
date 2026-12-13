# Referencia técnica de documentación

Consulta los apartados que correspondan al material. Su orden sirve para buscar ejemplos. El orden de la documentación lo determina el material de estudio.

## Machine learning tabular

Identifica primero qué predice el modelo y qué observa la métrica. En un pipeline de validación cruzada, sigue el flujo desde las columnas de entrada hasta las predicciones. Explica en qué partición se ajusta cada transformación y qué métrica usa la búsqueda para elegir hiperparámetros. Si el material compara modelos, relaciona el resultado con la partición y el criterio que se usaron. En clasificación, distingue puntuaciones, umbral y etiquetas. En clustering, explica cómo la métrica usada representa cohesión o separación. [Course 1, Módulos 4 y 5](course-map.md#course-1)

## Keras y TensorFlow

Explica cómo se conectan `Input`, capas y salidas en la API funcional. Si una capa personalizada es central, distingue los parámetros que crea y la transformación que ejecuta. En un flujo con `compile()` y `fit()`, indica qué pérdida, optimizador y métricas se configuran. Si el material usa un bucle personalizado, muestra qué operación registra gradientes con `GradientTape` y cuál actualiza los pesos. Para transferencia, identifica la base preentrenada, la nueva cabeza y qué capas se entrenan en cada etapa. [Course 2, Módulo 3](course-map.md#course-2) · [Course 3, Módulos 1, 2 y 5](course-map.md#course-3)

## PyTorch, entrenamiento y evaluación

Ubica cada objeto en el flujo. `Dataset` provee muestras, `DataLoader` las agrupa y `collate_fn` adapta los datos a la interfaz del modelo cuando se utiliza. Muestra las estructuras y dimensiones relevantes, la transformación en cada capa y qué parámetros se aprenden. Usa los nombres y valores reales cuando el material los indique.

En un ciclo de entrenamiento, conecta las puntuaciones o predicciones con los targets, la pérdida, los gradientes y la actualización de parámetros. Cuando el material lo desarrolla, explica que `optimizer.zero_grad()` limpia gradientes previos, `loss.backward()` calcula los nuevos y `optimizer.step()` actualiza parámetros. Diferencia el comportamiento de `model.train()` y `model.eval()` de la actualización de parámetros. La validación monitoriza generalización y puede servir para elegir parámetros guardados. La prueba mide el desempeño final. Describe el criterio usado en el material si aparece.

Incluye las variables de una fórmula junto al mecanismo que describen. Por ejemplo, en descenso por gradiente, el gradiente indica la dirección local en que aumenta la pérdida y la tasa de aprendizaje controla la magnitud de la actualización.

Para modelos de clasificación, conserva el contrato entre la salida, el target y la pérdida. Diferencia el caso binario del multiclase y verifica dónde se aplican sigmoide, softmax o `argmax` en el ejemplo. Cuando se enseñen dropout o batch normalization, describe qué hace cada capa en entrenamiento y evaluación. [Course 4, Módulo 5](course-map.md#course-4) · [Course 5, Módulos 1–4](course-map.md#course-5)

## Visión y comparación entre frameworks

En un pipeline de visión, sigue cómo cambian la forma de la imagen, los canales y los mapas de características. Describe las transformaciones de entrenamiento y las de evaluación según el lab. En un híbrido CNN–ViT, identifica de dónde salen los tokens visuales, cómo reciben información de posición y qué representación alimenta el clasificador. Para comparar modelos, comprueba datos, preprocesamiento, clase positiva, umbral y métricas. Distingue las métricas sobre etiquetas de las que usan puntuaciones, como ROC-AUC. [Course 5, Módulo 5](course-map.md#course-5) · [Course 6, Módulos 1–3](course-map.md#course-6)

## Representaciones NLP y clasificación de documentos

Relaciona texto, tokenización, vocabulario e índices cuando el flujo los incluya. Explica si cada lote usa padding, secuencias aplanadas con offsets o el mecanismo que muestre el ejemplo. Verifica qué estructura devuelve la función de colación y cómo la consume el modelo. [Course 7, Módulo 2](course-map.md#course-7) · [Course 8, Módulo 1](course-map.md#course-8)

Un vector one-hot tiene dimensión del vocabulario. Bag-of-words agrega presencia o frecuencia y pierde el orden. `nn.Embedding` devuelve un vector aprendido por token. `nn.EmbeddingBag` agrega los vectores y puede devolver uno por documento. En una entrada aplanada, los offsets identifican los comienzos de los documentos. Si el material usa gatos, perros e hipopótamos, o las categorías de AG News, conserva esos ejemplos cuando aclaren el mecanismo original.

En clasificación, conecta la representación con las capas y los logits de salida. Cada logit es un puntaje de una clase. `argmax` selecciona el índice de puntaje máximo. Si aparece softmax, explica por separado cómo convierte puntajes en probabilidades. Cuando corresponda, distingue una predicción de un modelo recién inicializado de las que produce después de entrenar.

## N-grams y modelado del lenguaje

Conserva el ejemplo de contexto utilizado. Un bigrama toma una palabra previa y un trigrama toma dos. Una ventana deslizante genera pares contexto–objetivo cuyo orden importa. Para la variante neuronal, describe el flujo real. Por ejemplo, índices del contexto → búsqueda de embeddings → concatenación → capa oculta → puntajes sobre el vocabulario → predicción. Conserva los pasos intermedios y las dimensiones cuando se enseñen.

## Word2Vec y embeddings preentrenados

Explica el objetivo de predicción que aprende las representaciones. CBOW usa palabras de contexto para predecir una palabra objetivo. Skip-Gram usa la palabra objetivo para predecir contexto. Identifica qué pesos representan los vectores aprendidos. Si se muestra GloVe, describe si los vectores preentrenados reemplazan o inicializan los embeddings en ese ejemplo.

## RNN y secuencia a secuencia

Distingue secuencia a secuencia, secuencia a etiqueta y etiqueta a secuencia cuando se presenten. En secuencia a secuencia, las longitudes de entrada y salida pueden diferir. Si el material relaciona la dependencia entre pasos con el supuesto IID, explica el papel del orden. Para una introducción breve a RNN, reúne las variables y el flujo en un mismo apartado. `x_t` es la entrada, `h_t` el estado oculto y `z_t` la salida. La entrada actual y el estado anterior permiten actualizar el estado y calcular la salida. Explica el desenrollado, greedy decoding, top-k, GRU o LSTM en la medida en que se desarrollen.

Si el foco es el entrenamiento y la inferencia de un modelo de traducción, conserva el preprocesamiento, los objetos y las dimensiones que se enseñen. Describe `SRC`, `TRG`, `BOS`, `EOS`, teacher forcing, el reshape de la salida o el paso de índices a palabras solo cuando formen parte del flujo. Si el ejemplo lo muestra, explica cómo el decoder inicia con `BOS`, predice un token por paso y termina con `EOS` o al alcanzar el límite. En los takeaways, prioriza la implementación que el recap enfatiza.
