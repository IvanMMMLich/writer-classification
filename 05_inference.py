# 05_inference.py
# Инференс — предсказываем автора для 21 тестового файла
# Решили использовать baseline модель (TF-IDF + LogReg) потому что
# она показала лучшую точность: 99.15% против 95.07% у нейросети

import json
import os

import joblib
import pandas as pd

from config import ID_TO_AUTHOR

# ─────────────────────────────────────────
# Загрузка модели и векторайзера
# ─────────────────────────────────────────

print("Загружаем модель и векторайзер...")
model = joblib.load("outputs/models/baseline_model.pkl")
vectorizer = joblib.load("outputs/models/tfidf_vectorizer.pkl")
print("  Готово")

# ─────────────────────────────────────────
# Загрузка тестовых данных
# ─────────────────────────────────────────

print("\nЗагружаем тестовые данные...")
with open("data/processed/test.json", "r", encoding="utf-8") as f:
    test = json.load(f)

test_texts = test["texts"]
test_ids = test["ids"]
print(f"  Тестовых файлов: {len(test_texts)}")

# ─────────────────────────────────────────
# Предсказание
# ─────────────────────────────────────────

print("\nПредсказываем авторов...")
X_test = vectorizer.transform(test_texts)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

# выводим результат в терминал с вероятностями
print(f"\n{'ID':<12} {'Предсказание':>5} {'Автор':<15} {'Уверенность':>12}")
print("-" * 50)
for file_id, pred, proba in zip(test_ids, predictions, probabilities):
    author = ID_TO_AUTHOR[pred]
    confidence = proba[pred]
    print(f"{file_id:<12} {pred:>5}      {author:<15} {confidence:>11.2%}")

# ─────────────────────────────────────────
# Сохранение submission.csv
# ─────────────────────────────────────────

submission = pd.DataFrame({
    "id": test_ids,
    "label": predictions
})

os.makedirs("outputs", exist_ok=True)
submission.to_csv("outputs/submission.csv", index=False)
print(f"\nСохранено: outputs/submission.csv")
print("\nСодержимое файла:")
print(submission.to_string(index=False))