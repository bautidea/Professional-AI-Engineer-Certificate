# Mapa de cursos y fuentes

Este mapa orienta la búsqueda dentro del repositorio. Abre el curso y el módulo que correspondan al pedido, y usa los archivos enlazados como punto de partida. Las rutas reflejan el checkout revisado el 22 de noviembre de 2026. Los títulos académicos que facilite el usuario prevalecen cuando difieran de los nombres en disco. Consulta el [programa del certificado](certificate-curriculum.md) para los objetivos y el temario oficial de los 13 cursos.

## Consultar cursos anteriores

| Si el pedido trata de… | Empieza por… |
| --- | --- |
| Modelos tabulares, métricas, validación o fuga de datos | [Course 1](#course-1), M2–M5. Usa [Course 4](#course-4), M3, para el flujo equivalente de partición y entrenamiento con PyTorch. |
| Forward, gradientes y optimización | [Course 2](#course-2), M1–M3, para los fundamentos en Keras. [Course 4](#course-4), M1–M3, para tensores, autograd y actualización explícita. [Course 5](#course-5), M4, para entrenamiento de redes profundas. |
| Visión, transferencia o comparación Keras/PyTorch | [Course 3](#course-3), M2, para aumento de datos y transferencia. [Course 5](#course-5), M5, para CNN en PyTorch. [Course 6](#course-6), M1–M3, para el pipeline completo y la comparación con protocolos comunes. |
| Atención y arquitecturas generativas | [Course 3](#course-3), M3–M4, para implementación en Keras. [Course 6](#course-6), M3, para atención sobre tokens visuales. [Course 7](#course-7), M1, para el panorama generativo y LLMs. |
| Tokenización, lotes, embeddings o predicción de texto | [Course 7](#course-7), M2, para tokenización y colación. [Course 8](#course-8), M1, para documentos y ventanas N-gram, y M2 para Word2Vec y seq2seq. |

Consulta un antecedente cuando ayude a explicar un prerrequisito o distinguir implementaciones. La cobertura del entregable sigue el material de su propia unidad y lo que pida el usuario.

## Course 1

[Machine Learning with Python](<../../Course 1 - ML with Python>). De la formulación de un problema de ML al entrenamiento y la evaluación con scikit-learn.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — Intro to ML](<../../Course 1 - ML with Python/Module 1 - Intro to ML>) | Ciclo de vida de ML, roles y ecosistema de scikit-learn. |
| [M2 — Linear and Logistic Regression](<../../Course 1 - ML with Python/Module 2 - Linear and Logistic Regression>) | Regresión lineal simple y múltiple, regresión polinómica y clasificación logística. |
| [M3 — Building Supervised Learning Models](<../../Course 1 - ML with Python/Module 3 - Building Supervised Learning Models>) | Clasificación multiclase, árboles, KNN, SVM, random forests, boosting y compromiso sesgo-varianza. |
| [M4 — Building Unsupervised Learning Models](<../../Course 1 - ML with Python/Module 4 - Building Unsupervised Learning Models>) | K-means, DBSCAN, HDBSCAN, clustering jerárquico, PCA, t-SNE, UMAP e ingeniería de variables. |
| [M5 — Evaluating and Validating Machine Learning Models](<../../Course 1 - ML with Python/Module 5 - Evaluating and Validating Machine Learning Models>) | Métricas por tipo de problema, validación cruzada, regularización, fuga de datos y selección con `Pipeline` y `GridSearchCV`. |
| [M6 — Final Project](<../../Course 1 - ML with Python/Module 6 - Final Project>) | Predicción de lluvia en Australia. El notebook de Titanic es el proyecto de práctica. |

Referencias directas. [Proyecto de predicción de lluvia](<../../Course 1 - ML with Python/Module 6 - Final Project/FinalProject_AUSWeather.ipynb>).

## Course 2

[Introduction to Deep Learning & Neural Networks with Keras](<../../Course 2 - Introduction to Deep Learning & Neural Networks with Keras>). Del perceptrón y el entrenamiento por gradientes a la implementación de redes y al uso de modelos preentrenados.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — Introduction to Deep Learning and Neural Networks](<../../Course 2 - Introduction to Deep Learning & Neural Networks with Keras/Module 1 - Introduction to Deep Learning and Neural Networks>) | Neuronas, perceptrón, activaciones y propagación hacia adelante. |
| [M2 — Basics of Deep Learning](<../../Course 2 - Introduction to Deep Learning & Neural Networks with Keras/Module 2 - Basics of Deep Learning>) | Descenso por gradiente, backpropagation, saturación de activaciones y desvanecimiento del gradiente. |
| [M3 — Keras and Deep Learning libraries](<../../Course 2 - Introduction to Deep Learning & Neural Networks with Keras/Module 3 - Keras and Deep Learning libraries>) | Modelos de regresión y clasificación en Keras y configuración del entrenamiento. |
| [M4 — Deep Learning Models](<../../Course 2 - Introduction to Deep Learning & Neural Networks with Keras/Module 4 - Deep Learning Models>) | Redes superficiales y profundas, CNN, RNN/LSTM, Transformers, autoencoders y modelos preentrenados. |
| [M5 — Final Project](<../../Course 2 - Introduction to Deep Learning & Neural Networks with Keras/Module 5 - Final Project>) | Clasificación de daños en aeronaves y generación de descripciones con modelos preentrenados. |

Referencias directas. [Proyecto de clasificación y captioning](<../../Course 2 - Introduction to Deep Learning & Neural Networks with Keras/Module 5 - Final Project/Final_Project_Classification_and_Captioning.ipynb>).

## Course 3

[Deep Learning with TensorFlow and Keras](<../../Course 3 - Deep Learning with Tensorflow and Keras>). Diseño de arquitecturas y control del entrenamiento en TensorFlow/Keras, con aplicaciones de visión, secuencias, generación y aprendizaje por refuerzo.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — Advanced Keras Functionalities](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 1 - Advanced Keras Functionalities>) | API funcional, subclases de modelos, capas personalizadas y ejecución eager de TensorFlow. |
| [M2 — Advanced CNNs in Keras](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 2 - Advanced CNNs in Keras>) | Aumento de datos, transferencia, procesamiento de imágenes y convolución transpuesta. |
| [M3 — Transformers in Keras](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 3 - Transformers in Keras>) | Atención, representación posicional, Transformers para secuencias y generación de texto. |
| [M4 — Unsupervised Learning and Generative Models](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 4 - Unsuperv Learn & Gen Modl>) | Autoencoders, difusión, GAN y aplicaciones no supervisadas en TensorFlow. |
| [M5 — Advanced Keras Techniques](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 5 - Advanced Keras Techniques>) | Bucles personalizados, callbacks, Keras Tuner, inicialización y optimización de modelos. |
| [M6 — Introduction to Reinforcement Learning with Keras](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 6 - Introduction to Reinforcement Learning with Keras>) | Estados, acciones, recompensas, Q-learning y Deep Q-Networks. |
| [M7 — Final Project](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 7 - Final Project>) | Clasificación de residuos mediante transferencia y fine-tuning. El notebook de clasificación de frutas es la práctica. |

Referencias directas. [Apuntes de aumento de datos](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 2 - Advanced CNNs in Keras/Advanced CNNs and Data Augmentation/Resume..docx>) · [Proyecto de clasificación de residuos](<../../Course 3 - Deep Learning with Tensorflow and Keras/Module 7 - Final Project/Final Proj-Classify Waste Products Using TL FT.ipynb>).

El notebook de aumento de datos está vacío en este checkout. Para esa sección están disponibles los apuntes y el README local.

## Course 4

[Introduction to Neural Networks with PyTorch](<../../Course 4 - Introduction to NN and PyTorch>). Tensores, diferenciación automática y entrenamiento explícito de modelos de regresión y clasificación.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — PyTorch Tensors and Datasets](<../../Course 4 - Introduction to NN and PyTorch/Module 1 - PyTorch Tensors and Datasets>) | Tensores 1D/2D, autograd, `Dataset` y transformaciones de imágenes. |
| [M2 — Linear Regression with PyTorch](<../../Course 4 - Introduction to NN and PyTorch/Module 2 - Linear Regression with PyTorch>) | Predicción lineal, pérdida, gradientes y ajuste de pendiente y sesgo. |
| [M3 — Linear Regression PyTorch Way](<../../Course 4 - Introduction to NN and PyTorch/Module 3 - Linear Regression PyTorch Way>) | SGD y minibatches, `DataLoader`, optimizadores y particiones de entrenamiento, validación y prueba. |
| [M4 — Multiple Output Linear Regression](<../../Course 4 - Introduction to NN and PyTorch/Module 4 - Multiple Output Linear Regression>) | Dimensiones de `nn.Linear` para múltiples variables de entrada y múltiples salidas. |
| [M5 — Logistic Regression for Classification](<../../Course 4 - Introduction to NN and PyTorch/Module 5 - LR for Classification>) | Clasificación logística, distribución de Bernoulli, máxima verosimilitud y entropía cruzada. |
| [M6 — Final projects](<../../Course 4 - Introduction to NN and PyTorch/Module 6 - Final projects>) | Proyecto final de predicción de partidas de League of Legends y práctica de clasificación de cáncer de mama. |

Referencias directas. [Entrenamiento por minibatches](<../../Course 4 - Introduction to NN and PyTorch/Module 3 - Linear Regression PyTorch Way/README.md>) · [Clasificación logística](<../../Course 4 - Introduction to NN and PyTorch/Module 5 - LR for Classification/README.md>).

El Módulo 1 local reúne los módulos 1 y 2 del syllabus de Coursera. El README del curso llega al Módulo 3. Los módulos 4–6 se localizan desde sus carpetas y el Módulo 5 tiene un encabezado que repite el nombre del Módulo 3. Para el título, contrasta el número de la carpeta y el contenido.

## Course 5

[Deep Learning with PyTorch](<../../Course 5 - Deep Learing with PyTorch>). De la clasificación binaria y multiclase al aprendizaje de representaciones con redes profundas y convolucionales.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — Logistic Regression Cross Entropy Loss](<../../Course 5 - Deep Learing with PyTorch/Modue 1  - Logistic Regression Cross Entropy Loss>) | Entropía cruzada en regresión logística y efectos de usar MSE con una mala inicialización. |
| [M2 — Softmax](<../../Course 5 - Deep Learing with PyTorch/Module 2 - Softmax>) | Softmax, `argmax`, logits y clasificación multiclase con MNIST. |
| [M3 — Shallow Neural Networks](<../../Course 5 - Deep Learing with PyTorch/Module 3 - Shallow NNs>) | Capas ocultas, capacidad, entradas multidimensionales, activaciones y vanishing gradients. |
| [M4 — Deep Neural Networks](<../../Course 5 - Deep Learing with PyTorch/Module 4 - Deep NNs>) | `nn.ModuleList`, dropout, inicialización, momentum y batch normalization. |
| [M5 — Convolutional Neural Networks](<../../Course 5 - Deep Learing with PyTorch/Module 5 - Convolutional NNs>) | Convolución, pooling, canales, arquitecturas CNN, transferencia y uso de GPU. |
| [M6 — Final Project](<../../Course 5 - Deep Learing with PyTorch/Module 6 - Final Project>) | Proyecto final de clasificación en FashionMNIST y práctica de clasificación de imágenes de anime. |

Referencias directas. [README de redes profundas](<../../Course 5 - Deep Learing with PyTorch/Module 4 - Deep NNs/README.md>) · [Proyecto de FashionMNIST](<../../Course 5 - Deep Learing with PyTorch/Module 6 - Final Project/final_project_2 FashionMNISTProject.ipynb>).

La carpeta del curso y la del Módulo 1 tienen erratas en disco. El README del curso describe un proyecto sobre MNIST. El syllabus oficial y los notebooks del Módulo 6 identifican FashionMNIST como proyecto final y la clasificación de anime como práctica.

## Course 6

[AI Capstone Project with Deep Learning](<../../Course 6 - AI Capstone Project with Deep Learning>). Clasificación binaria de terreno agrícola en imágenes satelitales con pipelines de datos, CNN y modelos híbridos CNN–ViT en Keras y PyTorch.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — Data Handling](<../../Course 6 - AI Capstone Project with Deep Learning/Module 1 - Data Handling>) | Carga en memoria y por generadores, transformaciones y aumento de datos en ambos frameworks. |
| [M2 — CNN Model Development](<../../Course 6 - AI Capstone Project with Deep Learning/Module 2 - CNN Model Development>) | Construcción de clasificadores CNN y evaluación comparativa de modelos. |
| [M3 — Vision Transformers Integration](<../../Course 6 - AI Capstone Project with Deep Learning/Module 3 - Vision Transformers Integration>) | Mapas de características como tokens, integración CNN–ViT y comparación con datos, preprocesamiento y métricas alineados. |

Referencias directas. [Evaluación de CNN](<../../Course 6 - AI Capstone Project with Deep Learning/Module 2 - CNN Model Development/08 - lab - Comparative Analysis of Keras & PyTorch Models.ipynb>) · [Evaluación de CNN–ViT](<../../Course 6 - AI Capstone Project with Deep Learning/Module 3 - Vision Transformers Integration/07 - lab - Comparing ViTs Keras vs Torch.ipynb>).

Las lecturas están numeradas junto a sus labs en cada módulo. Los datos, pesos y archivos auxiliares sirven para la ejecución. Los README y notebooks explican la configuración y los resultados documentados. Coursera registra la entrega como un cuarto módulo, descrito en el recap del proyecto.

## Course 7

[Generative AI and LLMs — Architecture and Data Preparation](<../../Course 7 - Generative AI and LLMs - Architecture and Data Prep>). Panorama de arquitecturas generativas y preparación de texto para servir lotes a un modelo.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — Generative AI Architecture](<../../Course 7 - Generative AI and LLMs - Architecture and Data Prep/Module 1 - Generative AI Architecture>) | RNN, Transformers, GAN, VAE y difusión, aplicaciones en NLP, entrenamiento, fine-tuning y alucinaciones. |
| [M2 — Data Preparation for LLMs](<../../Course 7 - Generative AI and LLMs - Architecture and Data Prep/Module 2 - Data Preparation for LLMs>) | Tokenización, vocabulario e índices, tokens especiales, padding, `Dataset`, `DataLoader`, función de colación y calidad de datos. |

Referencias directas. [Lab de tokenización](<../../Course 7 - Generative AI and LLMs - Architecture and Data Prep/Module 2 - Data Preparation for LLMs/labs/Implementing Tokenization.ipynb>) · [Lab de carga de texto](<../../Course 7 - Generative AI and LLMs - Architecture and Data Prep/Module 2 - Data Preparation for LLMs/labs/Creating an NLP Data Loader.ipynb>).

## Course 8

[Foundational Models for NLP & Language Understanding](<../../Course 8 - Gen AI Foundational Models for NLP  & Language Understanding>). Progresión desde la representación y clasificación de documentos a la predicción de palabras, el aprendizaje de embeddings y el modelado de secuencias.

| Módulo | Contenido que permite recuperar |
| --- | --- |
| [M1 — Fundamentals of Language Understanding](<../../Course 8 - Gen AI Foundational Models for NLP  & Language Understanding/Module 1 - Fundamentals of Language Understanding>) | One-hot, bag-of-words, embeddings y `nn.EmbeddingBag` para clasificar documentos. N-grams por frecuencias y con redes feedforward para predecir el siguiente token. |
| [M2 — Word2Vec and Sequence-to-Sequence](<../../Course 8 - Gen AI Foundational Models for NLP  & Language Understanding/Module 2 - Word2Vec and Sequence-to-Sequence>) | CBOW, Skip-Gram, GloVe, RNN/GRU/LSTM y traducción con encoder–decoder, teacher forcing e inferencia token a token. |

Referencias directas. [Sección de clasificación de documentos](<../../Course 8 - Gen AI Foundational Models for NLP  & Language Understanding/Module 1 - Fundamentals of Language Understanding/Language Understanding with NN/README.md>) · [Sección de N-grams](<../../Course 8 - Gen AI Foundational Models for NLP  & Language Understanding/Module 1 - Fundamentals of Language Understanding/N-Gram Model/README.md>) · [Apuntes de Word2Vec y seq2seq](<../../Course 8 - Gen AI Foundational Models for NLP  & Language Understanding/Module 2 - Word2Vec and Sequence-to-Sequence/Resume..docx>).

El Módulo 1 tiene README de módulo y de sus dos secciones. El Módulo 2 tiene apuntes y dos labs de Word2Vec. Para encoder–decoder y traducción, abre los apuntes del Módulo 2. Ese módulo y la raíz del curso carecen de README en este checkout.
