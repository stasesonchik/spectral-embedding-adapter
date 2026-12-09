# Сжатие эмбедингов

Дата составления: 3 сентября 2026

## Коротко

Эта тема про то, как уменьшать стоимость хранения и поиска по embedding-векторам, не теряя слишком много качества. В реальных системах это очень важно, потому что embeddings могут храниться:

- миллионами;
- десятками миллионов;
- иногда сотнями миллионов.

Даже небольшой выигрыш по размеру одного вектора дает большой экономический эффект.

Хороший исследовательский вопрос:

`Можно ли обучить embedding-модель, устойчивую к уменьшению размерности и квантизации, сохранив качество dense retrieval?`

## Почему тема актуальна в 2026

- RAG и enterprise search массово используются в проде;
- стоимость vector DB - это уже не академическая мелочь;
- в 2025-2026 активно изучают `PCA`, `quantization`, `PQ`, `binary/scalar quantization`, `compression-aware training`;
- тема очень хорошо защищается, потому что у нее ясная практическая ценность.

## Что такое сжатие эмбедингов

Основные способы:

- `dimensionality reduction` - уменьшаем число координат;
- `quantization` - уменьшаем точность координат;
- `product quantization` - кодируем вектор компактнее через кодовые книги;
- `binary quantization` - переводим в грубое дискретное представление.

## Что здесь исследовательского, а не просто инженерного

Если ты просто сделал PCA после обучения - это полезно, но может быть слабовато как диплом.

Сильнее звучит такой вопрос:

- можно ли обучать embeddings так, чтобы они лучше переносили сжатие?
- как соотносятся размерность, квантизация и retrieval quality?
- существует ли compression-aware sweet spot?

## Главные проблемы

### 1. Потеря информации при уменьшении размерности

Часть семантики неизбежно теряется. Вопрос не в том, "потеряется ли", а:

`как много качества можно сохранить при заданном уровне сжатия?`

### 2. Квантизационный шум

Чем грубее разрядность, тем сильнее искажается геометрия пространства.

### 3. Взаимодействие размерности и квантизации

Это не две независимые ручки. Сначала уменьшить размерность, потом квантовать - не то же самое, что квантовать исходный вектор. В 2026 это исследуют системно.

### 4. Не все модели одинаково устойчивы к сжатию

Высокомерные модели часто деградируют мягче, потому что в них больше избыточности, но это тоже зависит от данных и objective.

## Ключевые статьи

### 1. When Is 0.1% Enough? Analyzing the Combined Effects of Dimensionality Reduction and Quantization

Ссылка: https://arxiv.org/html/2606.01074v1

Смысловой перевод:

- авторы изучают совместный эффект уменьшения размерности и квантизации;
- показывают, что сжатие надо рассматривать совместно, а не по отдельности;
- practical trade-off можно измерять системно на retrieval-задачах.

Это почти идеальная статья-опора для диплома.

### 2. Optimization of Embeddings Storage for RAG Systems

Ссылка: https://arxiv.org/html/2505.00105v1

Ключевая мысль:

- higher-dimensional embeddings часто лучше переживают compression;
- PCA показывает себя как сильный и простой baseline;
- умеренное уменьшение размерности часто почти не убивает retrieval quality.

### 3. PCA-RAG: Principal Component Analysis for Efficient Retrieval-Augmented Generation

Ссылка: https://arxiv.org/html/2504.08386v1

Суть:

- PCA может заметно уменьшить размер индекса;
- при аккуратном выборе числа компонент потери качества могут быть малы;
- это сильный baseline для любого диплома по compression.

### 4. 4bit-Quantization in Vector-Embedding for RAG

Ссылка: https://arxiv.org/abs/2501.10534

Что полезно вынести:

- низкобитная квантизация может дать существенную экономию памяти;
- retrieval speed тоже выигрывает;
- тема особенно актуальна для resource-constrained deployment.

### 5. Hugging Face blog: Binary and Scalar Embedding Quantization

Ссылка: https://huggingface.co/blog/embedding-quantization

Почему полезно:

- это практический материал;
- хорошо объясняет, как quantization влияет на disk, memory, cost и speed;
- удобно брать как implementation-oriented reference.

## Что можно обучать в дипломе

### Вариант A. Compression-aware fine-tuning

Идея:

- обучать retriever так, чтобы его embeddings были устойчивы к последующему PCA/quantization;
- можно добавить auxiliary loss, который штрафует деградацию compressed embeddings.

### Вариант B. Teacher-student distillation

Teacher:

- широкие и "богатые" embeddings.

Student:

- компактные embeddings.

Цель:

- приблизить small vector к полезным свойствам large vector.

### Вариант C. Matryoshka-style training

Обучать модель так, чтобы усеченные префиксы embedding тоже сохраняли смысл. Это красиво объединяет тему размерности и тему compression.

## Возможные формулировки темы

### Практичная

`Исследование методов сжатия эмбединг-представлений для эффективного семантического поиска`

### С акцентом на обучение

`Дообучение embedding-модели, устойчивой к уменьшению размерности и квантизации, для задач dense retrieval`

### Более исследовательская

`Исследование влияния compression-aware обучения на качество и эффективность retrieval-эмбедингов`

## Гипотезы

- `H1`: умеренное снижение размерности почти не ухудшает retrieval quality.
- `H2`: compression-aware fine-tuning позволяет сохранить больше качества при одинаковой степени сжатия.
- `H3`: PCA + низкобитная квантизация может быть сильным baseline по качеству/памяти.
- `H4`: разные embedding-модели обладают разной compressibility.

## Что измерять

- `Recall@k`
- `MRR`
- `nDCG@k`
- размер вектора в байтах
- размер индекса
- latency поиска
- скорость индексации
- качество до и после сжатия
- относительная деградация качества

## Практический план

1. Взять baseline embedding model.
2. Дообучить ее на retrieval dataset.
3. Применить разные варианты compression:
   - PCA
   - scalar quantization
   - binary quantization
   - product quantization
4. При желании обучить compression-aware variant.
5. Сравнить качество и цену.
6. Построить кривые "качество-память" и "качество-latency".

## Почему тема сильная

- очень легко обосновать практическую значимость;
- есть обучение модели;
- хорошие и понятные метрики;
- можно сделать красивый demo;
- работа выглядит и как research, и как инженерная разработка.

## Риски

- если оставить только постобработку без обучения, диплом может выглядеть слишком прикладным;
- если сравнивать слишком много методов сразу, легко распылиться;
- нужна аккуратная реализация ANN/FAISS/Qdrant, чтобы latency была измерена честно.

## Полезные видео, курсы и практические материалы

- DeepLearning.AI: Retrieval Optimization: Tokenization to Vector Quantization  
  https://www.deeplearning.ai/courses/retrieval-optimization-from-tokenization-to-vector-quantization
- Hugging Face blog: Embedding Quantization  
  https://huggingface.co/blog/embedding-quantization
- Sentence Transformers docs: Embedding Quantization  
  https://sbert.net/examples/sentence_transformer/applications/embedding-quantization/README.html
- YouTube search по теме `embedding quantization rag`  
  https://www.youtube.com/results?search_query=embedding+quantization+rag
- YouTube search по теме `vector quantization retrieval`  
  https://www.youtube.com/results?search_query=vector+quantization+retrieval

## Что почитать в первую очередь

1. Combined Effects of Dimensionality Reduction and Quantization  
   https://arxiv.org/html/2606.01074v1
2. Optimization of Embeddings Storage for RAG Systems  
   https://arxiv.org/html/2505.00105v1
3. PCA-RAG  
   https://arxiv.org/html/2504.08386v1
4. 4bit-Quantization in Vector-Embedding for RAG  
   https://arxiv.org/abs/2501.10534
5. Hugging Face Embedding Quantization  
   https://huggingface.co/blog/embedding-quantization

## Что я бы советовал лично

Если тебе хочется тему, которая:

- современная;
- практичная;
- требует обучения модели;
- при этом не слишком абстрактная,

то compression - очень сильный вариант. Особенно хорошо она зайдет, если ты в дипломе покажешь не просто "сжал и посмотрел", а:

- обучил baseline;
- обучил compression-aware variant;
- сравнил качество и цену;
- дал конкретные рекомендации по deployment.

