# Классификация писателей по авторскому стилю

Проект по курсу машинного обучения. Задача — определить автора текстового отрывка среди 6 писателей.

## Авторы и метки классов

| Метка | Автор |
|-------|-------|
| 0 | О. Генри |
| 1 | К. Саймак |
| 2 | М. Булгаков |
| 3 | Р. Брэдбери |
| 4 | М. Фрай |
| 5 | Братья Стругацкие |

## Структура проекта

```
writer-classification/
├── data/
│   ├── train/          # обучающие тексты авторов
│   ├── test/           # 21 тестовый отрывок
│   └── processed/      # нарезанные чанки (генерируется)
├── outputs/
│   ├── plots/          # графики EDA и обучения
│   ├── models/         # сохранённые модели
│   └── submission.csv  # финальные предсказания
├── config.py           # все параметры проекта
├── 01_eda.py           # разведывательный анализ
├── 02_preprocessing.py # предобработка и нарезка
├── 03_baseline.py      # TF-IDF + LogisticRegression
├── 04_neural.py        # TextCNN нейросеть
├── 05_inference.py     # предсказание и submission
└── requirements.txt
```

## Результаты

| Модель | Val Accuracy |
|--------|-------------|
| TF-IDF + LogisticRegression | **99.15%** |
| TextCNN | 95.07% |

Для финального submission использована baseline модель как более точная.

## Установка и запуск

```bash
# клонировать репозиторий
git clone https://github.com/IvanMMMLich/writer-classification.git
cd writer-classification

# создать окружение и установить зависимости
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# скачать данные
python3 -c "
import kagglehub
path = kagglehub.competition_download('writerextnd')
print('Path:', path)
"

# запустить по порядку
python3 01_eda.py
python3 02_preprocessing.py
python3 03_baseline.py
python3 04_neural.py
python3 05_inference.py
```

## Подход

**Предобработка:** тексты авторов нарезаются на перекрывающиеся чанки по 200 слов с шагом 150 слов. Это даёт модели примеры сопоставимой длины с тестовыми отрывками.

**Baseline (TF-IDF + LogisticRegression):** TF-IDF строит матрицу частот слов и биграмм, логистическая регрессия классифицирует. Подход хорошо работает для авторского стиля — у каждого автора своя характерная лексика.

**Нейросеть (TextCNN):** свёрточная сеть с фильтрами размером 2, 3, 4 слова одновременно ловит биграммы, триграммы и 4-граммы. Обучалась 10 эпох с планировщиком learning rate.

## Метрика
Categorical Accuracy (платформа Kaggle).
