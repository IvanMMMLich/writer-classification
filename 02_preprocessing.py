# 02_preprocessing.py
# Предобработка данных — нарезаем большие тексты авторов на чанки,
# чистим текст и делаем train/val split
# На выходе получаем два списка: тексты и метки классов

import os
import re
import json
import random

from config import (
    TRAIN_DIR, TEST_DIR,
    LABEL_MAP, CHUNK_SIZE, CHUNK_STEP,
    VAL_SIZE, RANDOM_SEED
)

# фиксируем случайность чтобы результаты были воспроизводимы
random.seed(RANDOM_SEED)

# ─────────────────────────────────────────
# Очистка текста
# ─────────────────────────────────────────

def clean_text(text):
    """Убираем всё лишнее — оставляем только буквы и пробелы,
    приводим к нижнему регистру"""
    text = text.lower()
    # убираем всё кроме русских и латинских букв
    text = re.sub(r'[^а-яёa-z\s]', ' ', text)
    # убираем лишние пробелы
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ─────────────────────────────────────────
# Нарезка текста на чанки
# ─────────────────────────────────────────

def split_into_chunks(text, chunk_size=CHUNK_SIZE, step=CHUNK_STEP):
    """Нарезаем текст на перекрывающиеся чанки по chunk_size слов
    с шагом step — так у нас больше обучающих примеров и
    модель не теряет контекст на границах кусков"""
    words = clean_text(text).split()
    chunks = []
    for i in range(0, len(words) - chunk_size + 1, step):
        chunk = ' '.join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# ─────────────────────────────────────────
# Загрузка и нарезка обучающих данных
# ─────────────────────────────────────────

def load_train_data():
    """Загружаем тексты авторов, нарезаем на чанки,
    присваиваем числовые метки из LABEL_MAP"""
    texts, labels = [], []

    for filename in os.listdir(TRAIN_DIR):
        if not filename.endswith(".txt"):
            continue

        author = filename.replace(".txt", "")
        if author not in LABEL_MAP:
            print(f"  Пропускаем {filename} — автор не в LABEL_MAP")
            continue

        label = LABEL_MAP[author]
        path = os.path.join(TRAIN_DIR, filename)

        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = split_into_chunks(text)
        texts.extend(chunks)
        labels.extend([label] * len(chunks))

        print(f"  {author}: {len(chunks)} чанков (label={label})")

    return texts, labels

# ─────────────────────────────────────────
# Train / val split
# ─────────────────────────────────────────

def train_val_split(texts, labels, val_size=VAL_SIZE):
    """Делим данные на обучающую и валидационную выборки —
    перемешиваем чтобы в каждой части были все авторы"""
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)

    split_idx = int(len(texts) * (1 - val_size))
    train_texts = list(texts[:split_idx])
    train_labels = list(labels[:split_idx])
    val_texts = list(texts[split_idx:])
    val_labels = list(labels[split_idx:])

    return train_texts, train_labels, val_texts, val_labels

# ─────────────────────────────────────────
# Загрузка тестовых файлов
# ─────────────────────────────────────────

def load_test_data():
    """Загружаем 21 тестовый файл — чистим текст целиком,
    не нарезаем на чанки так как нужно предсказать одну метку на файл"""
    test_texts, test_ids = [], []

    for filename in sorted(os.listdir(TEST_DIR)):
        if not filename.endswith(".txt"):
            continue

        file_id = filename.replace(".txt", "")
        path = os.path.join(TEST_DIR, filename)

        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        test_texts.append(clean_text(text))
        test_ids.append(file_id)

    return test_texts, test_ids

# ─────────────────────────────────────────
# Сохранение обработанных данных
# ─────────────────────────────────────────

def save_processed(train_texts, train_labels, val_texts, val_labels,
                   test_texts, test_ids):
    """Сохраняем всё в JSON чтобы не пересчитывать при каждом запуске"""
    os.makedirs("data/processed", exist_ok=True)

    with open("data/processed/train.json", "w", encoding="utf-8") as f:
        json.dump({"texts": train_texts, "labels": train_labels}, f,
                  ensure_ascii=False)

    with open("data/processed/val.json", "w", encoding="utf-8") as f:
        json.dump({"texts": val_texts, "labels": val_labels}, f,
                  ensure_ascii=False)

    with open("data/processed/test.json", "w", encoding="utf-8") as f:
        json.dump({"texts": test_texts, "ids": test_ids}, f,
                  ensure_ascii=False)

    print(f"\nСохранено в data/processed/")
    print(f"  train.json: {len(train_texts)} примеров")
    print(f"  val.json:   {len(val_texts)} примеров")
    print(f"  test.json:  {len(test_texts)} примеров")

# ─────────────────────────────────────────
# Запуск
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Загружаем и нарезаем тексты авторов...")
    texts, labels = load_train_data()

    print(f"\nВсего чанков: {len(texts)}")
    print(f"Делаем train/val split (val={VAL_SIZE})...")
    train_texts, train_labels, val_texts, val_labels = train_val_split(
        texts, labels
    )

    print(f"  Train: {len(train_texts)}")
    print(f"  Val:   {len(val_texts)}")

    print("\nЗагружаем тестовые файлы...")
    test_texts, test_ids = load_test_data()
    print(f"  Тестовых файлов: {len(test_texts)}")

    save_processed(train_texts, train_labels, val_texts, val_labels,
                   test_texts, test_ids)

    print("\nПредобработка завершена.")