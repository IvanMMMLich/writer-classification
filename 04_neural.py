# 04_neural.py
# Нейросетевая модель — TextCNN
# Решили использовать TextCNN потому что:
# 1. Свёрточные сети хорошо ловят локальные паттерны (характерные n-граммы автора)
# 2. Работает быстрее LSTM на больших данных
# 3. Проще в настройке чем трансформеры

import json
import os
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import (
    PLOTS_DIR, RANDOM_SEED, NUM_CLASSES, VOCAB_SIZE,
    MAX_SEQ_LEN, EMBED_DIM, NUM_EPOCHS, BATCH_SIZE,
    LEARNING_RATE, ID_TO_AUTHOR
)

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

# фиксируем случайность для воспроизводимости
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# используем GPU если есть, иначе CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используем устройство: {device}")

# ─────────────────────────────────────────
# Словарь и токенизация
# ─────────────────────────────────────────

class Vocabulary:
    """Строим словарь из обучающих текстов —
    каждому слову присваиваем уникальный индекс"""

    def __init__(self, max_size=VOCAB_SIZE):
        self.max_size = max_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}  # PAD — заполнитель, UNK — неизвестное слово
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}

    def build(self, texts):
        """Считаем частоты слов и берём топ max_size"""
        from collections import Counter
        counter = Counter()
        for text in texts:
            counter.update(text.split())

        # берём самые частые слова — редкие слова мало помогают модели
        for word, _ in counter.most_common(self.max_size - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        print(f"  Размер словаря: {len(self.word2idx)}")

    def encode(self, text, max_len=MAX_SEQ_LEN):
        """Переводим текст в последовательность индексов,
        обрезаем или дополняем до max_len"""
        words = text.split()[:max_len]
        indices = [self.word2idx.get(w, 1) for w in words]  # 1 = UNK
        # дополняем нулями до max_len
        indices += [0] * (max_len - len(indices))
        return indices

# ─────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────

class AuthorDataset(Dataset):
    """PyTorch Dataset — оборачивает наши тексты и метки
    чтобы DataLoader мог делать батчи"""

    def __init__(self, texts, labels, vocab):
        self.encoded = [vocab.encode(t) for t in texts]
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.tensor(self.encoded[idx], dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

# ─────────────────────────────────────────
# Архитектура TextCNN
# ─────────────────────────────────────────

class TextCNN(nn.Module):
    """TextCNN — свёрточная сеть для классификации текста.
    Идея: несколько свёрток с разными размерами окна ловят
    биграммы, триграммы и 4-граммы одновременно,
    потом берём максимальное значение по каждому фильтру (max pooling)"""

    def __init__(self, vocab_size, embed_dim, num_classes,
                 num_filters=128, filter_sizes=(2, 3, 4)):
        super().__init__()

        # слой эмбеддингов — каждое слово → вектор embed_dim размерности
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # свёрточные слои с разными размерами окна
        # каждый ловит n-граммы своего размера
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embed_dim,
                out_channels=num_filters,
                kernel_size=fs
            )
            for fs in filter_sizes
        ])

        self.dropout = nn.Dropout(0.5)  # регуляризация — отключаем 50% нейронов при обучении

        # финальный классификатор
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)          # (batch, seq_len, embed_dim)
        emb = emb.permute(0, 2, 1)       # (batch, embed_dim, seq_len) — формат для Conv1d

        # применяем каждую свёртку и берём максимум
        pooled = []
        for conv in self.convs:
            c = torch.relu(conv(emb))    # (batch, num_filters, seq_len - kernel_size + 1)
            p = c.max(dim=2).values      # max pooling по времени → (batch, num_filters)
            pooled.append(p)

        out = torch.cat(pooled, dim=1)   # склеиваем результаты всех свёрток
        out = self.dropout(out)
        out = self.fc(out)               # (batch, num_classes)
        return out

# ─────────────────────────────────────────
# Обучение
# ─────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    """Один проход по обучающей выборке"""
    model.train()
    total_loss, correct, total = 0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)

    return total_loss / total, correct / total

def eval_epoch(model, loader, criterion):
    """Один проход по валидационной выборке без обучения"""
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)

            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels

# ─────────────────────────────────────────
# Графики обучения
# ─────────────────────────────────────────

def plot_training(train_losses, val_losses, train_accs, val_accs):
    """График loss и accuracy по эпохам —
    показывает как модель обучалась и нет ли переобучения"""
    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, train_losses, label='Train Loss', marker='o')
    axes[0].plot(epochs, val_losses, label='Val Loss', marker='o')
    axes[0].set_title('Loss по эпохам')
    axes[0].set_xlabel('Эпоха')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, train_accs, label='Train Accuracy', marker='o')
    axes[1].plot(epochs, val_accs, label='Val Accuracy', marker='o')
    axes[1].set_title('Accuracy по эпохам')
    axes[1].set_xlabel('Эпоха')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, '05_neural_training.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранён график: {path}")

def plot_confusion_matrix(y_true, y_pred):
    """Confusion matrix для нейросети"""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    labels = [ID_TO_AUTHOR[i] for i in range(NUM_CLASSES)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, data, title in zip(
        axes,
        [cm, cm_norm],
        ['Confusion Matrix (абсолютные числа)',
         'Confusion Matrix (нормализованная)']
    ):
        im = ax.imshow(data, interpolation='nearest', cmap='Blues',
                       vmin=0, vmax=data.max())
        ax.set_title(title, fontsize=12)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
        ax.set_xlabel('Предсказано')
        ax.set_ylabel('Реально')
        plt.colorbar(im, ax=ax)

        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                val = data[i, j]
                fmt = str(int(val)) if data is cm else f'{val:.2f}'
                ax.text(j, i, fmt, ha='center', va='center', fontsize=9,
                        color='white' if val > data.max() / 2 else 'black')

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, '06_neural_confusion_matrix.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранён график: {path}")

# ─────────────────────────────────────────
# Запуск
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Загружаем данные...")
    with open("data/processed/train.json", "r", encoding="utf-8") as f:
        train = json.load(f)
    with open("data/processed/val.json", "r", encoding="utf-8") as f:
        val = json.load(f)

    print("Строим словарь...")
    vocab = Vocabulary()
    vocab.build(train["texts"])

    print("Создаём датасеты...")
    train_dataset = AuthorDataset(train["texts"], train["labels"], vocab)
    val_dataset = AuthorDataset(val["texts"], val["labels"], vocab)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    print("Создаём модель...")
    model = TextCNN(
        vocab_size=len(vocab.word2idx),
        embed_dim=EMBED_DIM,
        num_classes=NUM_CLASSES
    ).to(device)

    # считаем количество параметров
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Параметров в модели: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # планировщик — уменьшаем lr если val loss не улучшается 2 эпохи подряд
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=2, factor=0.5
    )

    print(f"\nОбучаем {NUM_EPOCHS} эпох...")
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc, val_preds, val_labels = eval_epoch(
            model, val_loader, criterion
        )
        scheduler.step(vl_loss)

        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        train_accs.append(tr_acc)
        val_accs.append(vl_acc)

        print(f"  Эпоха {epoch:2d}/{NUM_EPOCHS} | "
              f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val loss={vl_loss:.4f} acc={vl_acc:.4f}")

        # сохраняем лучшую модель
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), "outputs/models/textcnn_best.pt")
            print(f"    → Лучшая модель сохранена (val acc={vl_acc:.4f})")

    print(f"\nЛучшая val accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")

    # загружаем лучшую модель для финальной оценки
    model.load_state_dict(torch.load("outputs/models/textcnn_best.pt",
                                     map_location=device))
    _, _, val_preds, val_labels = eval_epoch(model, val_loader, criterion)

    print("\nClassification Report:")
    labels_names = [ID_TO_AUTHOR[i] for i in range(NUM_CLASSES)]
    print(classification_report(val_labels, val_preds,
                                target_names=labels_names))

    plot_training(train_losses, val_losses, train_accs, val_accs)
    plot_confusion_matrix(val_labels, val_preds)

    # сохраняем словарь для inference
    torch.save(vocab, "outputs/models/vocab.pt")
    print("\nНейросеть обучена. Все файлы сохранены в outputs/models/")