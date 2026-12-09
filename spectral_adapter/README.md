# Спектральное преобразование эмбедингов

Проект исследовательской ВКР: фиксированные PCA-направления, обучаемые положительные масштабы и регуляризация поправок к начальному спектральному преобразованию.

Ядро обучается на готовых векторах запросов и документов. Теперь также реализован воспроизводимый конвейер BEIR для NFCorpus/FiQA, кэширование E5-эмбеддингов, graded qrels и точный косинусный поиск. Первый пилот NFCorpus выполнен; он не устанавливает научную новизну или устойчивое преимущество.

## Файлы

| Файл | Назначение |
|---|---|
| [THEORY.md](THEORY.md) | Объяснение метода, формулы, ограничения и источники |
| [THESIS.md](THESIS.md) | Рабочий текст диплома, который будем дополнять |
| [spectral_adapter.py](spectral_adapter.py) | Реализация PCA, обучения весов, преобразования и метрик |
| [run_experiment.py](run_experiment.py) | Командная строка: `demo`, `train`, `transform` |
| [tests/test_spectral_adapter.py](tests/test_spectral_adapter.py) | Проверки градиента, метрик, обучения и сериализации |
| [beir_data.py](beir_data.py) | Загрузка и проверка официальных BEIR NFCorpus/FiQA |
| [prepare_beir.py](prepare_beir.py) | Пакетное кодирование E5 и кэш с метаданными |
| [run_beir_experiment.py](run_beir_experiment.py) | Dev-подбор и точная test-оценка по полным qrels |
| [RESULTS_NFCORPUS.md](RESULTS_NFCORPUS.md) | Протокол и фактические результаты реального пилота |
| [results/demo_v1/report.json](results/demo_v1/report.json) | Отчёт уже выполненного синтетического запуска |
| [results/demo_v1/model.npz](results/demo_v1/model.npz) | Обученная на синтетике модель; для реальных данных её нужно переобучить |

## Быстрый запуск

В этой папке уже создано окружение `.venv` с NumPy. Проверено на Python 3.14.3 и NumPy 2.5.3, CPU. Из терминала:

```bash
cd /Users/stanislavmalarcuk/Desktop/диплом/spectral_adapter
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run_experiment.py demo --output results/my_demo
```

Каждому запуску нужна новая или пустая папка. Существующие результаты программа не перезаписывает.

Для создания окружения на другой машине используйте Python 3.10 или новее:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Точные версии и параметры каждого эксперимента сохраняются в `report.json`. Для повторения окружения текущего запуска: `requirements-lock.txt`. Совместимость закреплённой версии NumPy с иной версией Python нужно учитывать отдельно.

Для реального пилота нужны дополнительные зависимости:

```bash
.venv/bin/python -m pip install -r requirements-real.txt
```

Полный проверенный lock находится в `requirements-real-lock.txt`.

## Повтор NFCorpus

```bash
.venv/bin/python prepare_beir.py \
  --dataset nfcorpus \
  --data-root data/beir \
  --output data/cache/nfcorpus_e5_small_v2_full.npz \
  --batch-size 16 \
  --device cpu

.venv/bin/python run_beir_experiment.py \
  --dataset nfcorpus \
  --dataset-dir data/beir/nfcorpus \
  --embeddings data/cache/nfcorpus_e5_small_v2_full.npz \
  --output results/nfcorpus_e5_small_v2_pilot_seed42 \
  --dimensions 64 128 256 \
  --gamma-grid 0.25 0.5 0.75 \
  --regularization-grid 0.001 0.01 0.1 \
  --epochs 20 --eval-every 2 \
  --batch-size 64 --negatives 32 \
  --learning-rate 0.03 --temperature 0.1 --seed 42
```

Для FiQA используются те же команды с `--dataset fiqa`; ядро алгоритма не меняется. Архив FiQA и его эмбеддинги в этом этапе не загружались.
Совместимый существующий кэш `prepare_beir.py` переиспользует. Если модель, ревизия, preprocessing, хеши данных или размер подмножества отличаются, программа требует новый путь и не перезаписывает файл.

## Что реализовано

1. PCA по явно заданному набору документов через SVD.
2. Инициализация частичным whitening с фиксированной `gamma`.
3. Обучение положительных масштабов по contrastive cross-entropy с отрицательными примерами.
4. Квадратичная регуляризация логарифмических поправок, устранение общего масштаба и ограничение поправок.
5. Поддержка нескольких positives, graded nDCG и исключение всех известных positives из negatives.
6. Выбор лучшей эпохи по validation nDCG@10, включая необученное состояние.
7. Сравнение с исходными векторами, центрированием, PCA, whitening и начальным преобразованием.
8. Сохранение и повторная загрузка модели, преобразование новых векторов.

Это не полное дообучение энкодера и не реализация SpecTemp. В минимальной модели обучается `k` чисел с одним ограничением общего масштаба.

## Обучение на своих данных

Нужен NPZ-архив с девятью массивами. Все эмбединги должны быть рассчитаны совместимым энкодером и одинаковым способом; допустимы соответствующие модели разные инструкции для запросов и документов.

| Ключ | Форма | Содержимое |
|---|---|---|
| `train_documents` | `N_train x d` | Обучающие документы |
| `train_queries` | `Q_train x d` | Обучающие запросы |
| `train_positive_ids` | `Q_train` | Целые индексы релевантных строк в `train_documents` |
| `val_documents` | `N_val x d` | Документы validation |
| `val_queries` | `Q_val x d` | Запросы validation |
| `val_positive_ids` | `Q_val` | Индексы в `val_documents` |
| `test_documents` | `N_test x d` | Документы test |
| `test_queries` | `Q_test x d` | Запросы test |
| `test_positive_ids` | `Q_test` | Индексы в `test_documents` |

Индексы начинаются с нуля; это не внешние идентификаторы документов. Например, `train_positive_ids[3] = 17` означает, что для четвёртого обучающего запроса релевантна восемнадцатая строка обучающих документов.

Этот упрощённый NPZ-CLI сохраняет старый формат с одним positive на запрос. Python API и BEIR-конвейер также принимают sparse `Qrels` с несколькими graded positives. Векторы могут быть float32 или float64, но не должны содержать NaN, бесконечности или давать нулевую проекцию.

Для NFCorpus/FiQA эмбеддинги готовит `prepare_beir.py`, фиксирующий модель, ревизию, preprocessing и хеши данных. Исходные векторы перед PCA ядро дополнительно не нормализует.

Пример запуска после подготовки архива:

```bash
.venv/bin/python run_experiment.py train \
  --data data/retrieval_embeddings.npz \
  --output results/real_k128_seed42 \
  --dim 128 \
  --epochs 60 \
  --gamma 0.5 \
  --regularization 0.01 \
  --seed 42
```

`--dim` не должен превышать численный ранг train-корпуса. Число train-документов должно быть не меньше двух. Для содержательного обучения масштабов выбирайте `k >= 2`.

Обучение не использует test. Гиперпараметры тоже нужно выбирать по validation; повторный просмотр test при подборе нарушает независимость оценки.

## Формирование NPZ

Если массивы уже получены вашим кодом, их можно сохранить стандартным NumPy:

```python
import numpy as np

# Each variable below is a prepared array, not a text string.
np.savez_compressed(
    "data/retrieval_embeddings.npz",
    train_documents=train_documents,
    train_queries=train_queries,
    train_positive_ids=train_positive_ids,
    val_documents=val_documents,
    val_queries=val_queries,
    val_positive_ids=val_positive_ids,
    test_documents=test_documents,
    test_queries=test_queries,
    test_positive_ids=test_positive_ids,
)
```

Готовый пример формата уже находится в `results/demo_v1/dataset.npz`. Это синтетика, а не текстовый датасет.

## Применение сохранённой модели

```bash
.venv/bin/python run_experiment.py transform \
  --model results/real_k128_seed42/model.npz \
  --input data/new_documents.npy \
  --output data/new_documents_k128.npy
```

Точно так же преобразуются запросы. Входной массив должен иметь форму `N x d` и происходить из того же пространства энкодера. Выход - нормированные векторы float32 формы `N x k`. Существующий файл результата не перезаписывается.

Через Python API:

```python
import numpy as np
from spectral_adapter import SpectralAdapter, TrainConfig

with np.load("data/retrieval_embeddings.npz", allow_pickle=False) as data:
    model = SpectralAdapter(n_components=128, gamma=0.5)
    model.fit_pca(data["train_documents"])
    model.fit(
        data["train_queries"],
        data["train_documents"],
        data["train_positive_ids"],
        config=TrainConfig(epochs=60, regularization=0.01),
        validation=(data["val_queries"], data["val_documents"], data["val_positive_ids"]),
    )
    compressed = model.transform(data["test_documents"])
    model.save("results/my_model.npz")
```

`fit` начинает обучение поправок заново; это не продолжение предыдущего optimizer state. Без validation API оставляет последнюю эпоху. `fit_pca` также сбрасывает ранее обученные поправки.

## Артефакты запуска

- `model.npz`: среднее, PCA-направления, собственные значения, поправки, параметры и история.
- `report.json`: метрики test, настройки, размеры данных, версии окружения и SHA-256 данных.
- `history.json`: loss по эпохам и периодические validation-метрики.
- `weights.csv`: дисперсии компонент, обученные поправки и относительные веса.
- `test_documents_transformed.npy`, `test_queries_transformed.npy`: итоговые float32-векторы.
- `dataset.npz`: только для демо, чтобы его данные можно было повторно загрузить через `train`.

Формат NPZ не использует pickle. При загрузке проверяются версия, размеры, конечность параметров и ортонормированность PCA-базиса.

## Ограничения первой версии

Используются случайные negatives с возвращением; нет hard-negative mining, ANN, GPU-кодирования и дообучения энкодера. Полный SVD и точный поиск подходят для умеренных наборов, а не для миллионов документов. Утечки дубликатов и совместимость энкодеров нужно проверять при подготовке данных.

Графики, SpecTemp и полная обучаемая проекция пока не реализованы. Нельзя заявлять победу над ними по текущему отчёту. Расчёт байтов в отчёте относится к самим float32-векторам, а не ко всему индексу или процессу.

## Следующий шаг

Повторить NFCorpus с несколькими seed, подключить FiQA тем же конвейером и добавить корректные сравнения с SpecTemp и полной обучаемой линейной проекцией. До этого выводы по одному pilot seed остаются предварительными.
