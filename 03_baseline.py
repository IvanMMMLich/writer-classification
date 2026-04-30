# 03_baseline.py
# Baseline модель — TF-IDF + LogisticRegression
# Решили начать с этого подхода потому что:
# 1. TF-IDF хорошо ловит характерную лексику автора
# 2. LogisticRegression быстро обучается и легко интерпретируется
# 3. Это даст нам планку качества для сравнения с нейросетью

import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
import joblib

from config import (PLOTS_DIR, TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE,
                    RANDOM_SEED, ID_TO_AUTHOR, NUM_CLASSES)

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

# ─────────────────────────────────────────
# Загрузка обработанных данных
# ─────────────────────────────────────────

def load_data():
    """Загружаем train/val из JSON который подготовил 02_preprocessing.py"""
    with open("data/processed/train.json", "r", encoding="utf-8") as f:
        train = json.load(f)
    with open("data/processed/val.json", "r", encoding="utf-8") as f:
        val = json.load(f)
    return (train["texts"], train["labels"],
            val["texts"], val["labels"])

# ─────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred):
    """Строим confusion matrix — показывает где модель ошибается
    и каких авторов путает между собой"""
    cm = confusion_matrix(y_true, y_pred)

    # нормализуем по строкам чтобы видеть доли а не абсолютные числа
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    labels = [ID_TO_AUTHOR[i] for i in range(NUM_CLASSES)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # левый — абсолютные числа
    im0 = axes[0].imshow(cm, interpolation='nearest', cmap='Blues')
    axes[0].set_title('Confusion Matrix (абсолютные числа)', fontsize=12)
    axes[0].set_xticks(range(NUM_CLASSES))
    axes[0].set_yticks(range(NUM_CLASSES))
    axes[0].set_xticklabels(labels, rotation=45, ha='right')
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel('Предсказано')
    axes[0].set_ylabel('Реально')
    plt.colorbar(im0, ax=axes[0])

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            axes[0].text(j, i, str(cm[i, j]),
                         ha='center', va='center', fontsize=9,
                         color='white' if cm[i, j] > cm.max() / 2 else 'black')

    # правый — нормализованный
    im1 = axes[1].imshow(cm_norm, interpolation='nearest',
                          cmap='Blues', vmin=0, vmax=1)
    axes[1].set_title('Confusion Matrix (нормализованная)', fontsize=12)
    axes[1].set_xticks(range(NUM_CLASSES))
    axes[1].set_yticks(range(NUM_CLASSES))
    axes[1].set_xticklabels(labels, rotation=45, ha='right')
    axes[1].set_yticklabels(labels)
    axes[1].set_xlabel('Предсказано')
    axes[1].set_ylabel('Реально')
    plt.colorbar(im1, ax=axes[1])

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            axes[1].text(j, i, f'{cm_norm[i, j]:.2f}',
                         ha='center', va='center', fontsize=9,
                         color='white' if cm_norm[i, j] > 0.5 else 'black')

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, '04_baseline_confusion_matrix.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранён график: {path}")

# ─────────────────────────────────────────
# Запуск
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Загружаем данные...")
    train_texts, train_labels, val_texts, val_labels = load_data()
    print(f"  Train: {len(train_texts)}, Val: {len(val_texts)}")

    # TF-IDF векторизация — решили взять биграммы потому что
    # характерные фразы автора лучше ловятся парами слов
    print("\nВекторизация TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True  # логарифмируем частоты — сглаживает очень частые слова
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    print(f"  Размер матрицы признаков: {X_train.shape}")

    # обучаем логистическую регрессию — выбрали её потому что
    # она хорошо работает на разреженных TF-IDF матрицах
    # и даёт вероятности классов а не только предсказание
    print("\nОбучаем LogisticRegression...")
    model = LogisticRegression(
        max_iter=1000,
        C=5.0,           # сила регуляризации — подобрали эмпирически
        solver='lbfgs',  # хорошо работает для многоклассовых задач
        random_state=RANDOM_SEED,
        n_jobs=-1        # используем все ядра процессора
    )
    model.fit(X_train, train_labels)

    # оцениваем качество на валидационной выборке
    print("\nОцениваем модель...")
    val_pred = model.predict(X_val)
    acc = accuracy_score(val_labels, val_pred)
    print(f"\n  Accuracy на val: {acc:.4f} ({acc*100:.2f}%)")

    print("\nClassification Report:")
    labels_names = [ID_TO_AUTHOR[i] for i in range(NUM_CLASSES)]
    print(classification_report(val_labels, val_pred,
                                target_names=labels_names))

    # строим confusion matrix
    plot_confusion_matrix(val_labels, val_pred)

    # сохраняем модель и векторайзер чтобы использовать в inference
    joblib.dump(model, "outputs/models/baseline_model.pkl")
    joblib.dump(vectorizer, "outputs/models/tfidf_vectorizer.pkl")
    print("\nМодель сохранена в outputs/models/")
    print("Baseline завершён.")