# 01_eda.py
# Разведывательный анализ данных (EDA)
# Смотрим на объём текстов, распределение по авторам,
# и характерные слова каждого автора — это поможет понять данные
# перед тем как строить модель

import os
import re
from collections import Counter

import matplotlib
matplotlib.use('Agg')  # сохраняем графики без GUI
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import pymorphy3

from config import TRAIN_DIR, PLOTS_DIR

# создаём папку для графиков если её нет
os.makedirs(PLOTS_DIR, exist_ok=True)

# инициализируем лемматизатор — приводит слова к начальной форме
# например "шёл", "идёт", "шли" → "идти"
morph = pymorphy3.MorphAnalyzer()

# вшиваем стоп-слова прямо в код — надёжнее чем тянуть из nltk
# это самые частые слова русского языка которые не несут смысла
STOPWORDS = {
    'и', 'в', 'на', 'с', 'по', 'что', 'как', 'это', 'он', 'она',
    'они', 'мы', 'я', 'ты', 'но', 'а', 'или', 'не', 'то', 'все',
    'был', 'была', 'были', 'так', 'его', 'её', 'их', 'же', 'бы',
    'из', 'за', 'к', 'о', 'от', 'до', 'при', 'для', 'уже', 'еще',
    'ещё', 'чтобы', 'когда', 'если', 'есть', 'быть', 'этот', 'эта',
    'эти', 'там', 'вот', 'ему', 'ей', 'им', 'меня', 'себя', 'даже',
    'только', 'мне', 'него', 'них', 'ним', 'под', 'над', 'раз',
    'потому', 'теперь', 'после', 'перед', 'между', 'можно', 'надо',
    'нет', 'кто', 'чем', 'тоже', 'совсем', 'просто', 'один', 'одна',
    'снова', 'вдруг', 'будет', 'будто', 'всего', 'всегда', 'никогда',
    'пока', 'больше', 'такой', 'такая', 'такое', 'здесь', 'тогда',
    'почему', 'зачем', 'себе', 'свой', 'своей', 'своего', 'свою',
    'свои', 'хотя', 'ведь', 'лишь', 'тут', 'где', 'куда', 'того',
    'нас', 'вас', 'вам', 'нам', 'сам', 'сама', 'два', 'через',
    'очень', 'потом', 'тебя', 'говорить', 'сказать', 'спросить',
    'мочь', 'хотеть', 'знать', 'видеть', 'идти', 'стать', 'делать',
    'который', 'которая', 'которое', 'которые', 'этого', 'этой',
    'тот', 'та', 'те', 'весь', 'вся', 'всё', 'наш', 'ваш', 'твой',
    'мой', 'моя', 'моё', 'свой', 'нибудь', 'либо', 'кое', 'ни',
    'ещё', 'уж', 'вон', 'вот', 'ну', 'да', 'нет', 'ой', 'ах'
}

# ─────────────────────────────────────────
# Загрузка текстов
# ─────────────────────────────────────────

def load_texts():
    """Загружаем все обучающие тексты в словарь {автор: текст}"""
    texts = {}
    for filename in os.listdir(TRAIN_DIR):
        if filename.endswith(".txt"):
            author = filename.replace(".txt", "")
            path = os.path.join(TRAIN_DIR, filename)
            with open(path, "r", encoding="utf-8") as f:
                texts[author] = f.read()
    return texts

# ─────────────────────────────────────────
# Очистка и лемматизация
# ─────────────────────────────────────────

def clean_text(text):
    """Убираем всё кроме букв, приводим к нижнему регистру"""
    text = text.lower()
    text = re.sub(r'[^а-яёa-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_meaningful_words(text):
    """Лемматизируем слова и убираем стоп-слова —
    так мы видим реально характерные слова автора,
    а не просто самые частые слова русского языка"""
    words = clean_text(text).split()
    result = []
    for word in words:
        if len(word) < 3:
            continue
        # приводим к начальной форме через pymorphy3
        lemma = morph.parse(word)[0].normal_form
        if lemma not in STOPWORDS:
            result.append(lemma)
    return result

# ─────────────────────────────────────────
# Вывод статистики в терминал
# ─────────────────────────────────────────

def print_stats(texts):
    """Печатаем базовую статистику — видим дисбаланс между авторами"""
    print("\n=== Статистика по авторам ===")
    print(f"{'Автор':<15} {'Символов':>10} {'Слов':>10} {'Строк':>8}")
    print("-" * 50)
    for author, text in texts.items():
        words = clean_text(text).split()
        lines = text.count('\n')
        print(f"{author:<15} {len(text):>10,} {len(words):>10,} {lines:>8,}")

# ─────────────────────────────────────────
# График 1 — объём текстов по авторам
# ─────────────────────────────────────────

def plot_text_sizes(texts):
    """Смотрим сколько слов у каждого автора —
    важно понять есть ли дисбаланс в данных"""
    authors, word_counts = [], []
    for author, text in texts.items():
        authors.append(author)
        word_counts.append(len(clean_text(text).split()))

    pairs = sorted(zip(word_counts, authors), reverse=True)
    word_counts, authors = zip(*pairs)

    plt.figure(figsize=(10, 5))
    bars = plt.bar(authors, word_counts, color='steelblue', edgecolor='black')
    plt.title('Количество слов у каждого автора', fontsize=14)
    plt.xlabel('Автор')
    plt.ylabel('Количество слов')
    plt.xticks(rotation=15)

    for bar, count in zip(bars, word_counts):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1000,
                 f'{count:,}', ha='center', fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, '01_word_counts.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранён график: {path}")

# ─────────────────────────────────────────
# График 2 — топ-20 слов каждого автора
# ─────────────────────────────────────────

def plot_top_words(texts):
    """Топ-20 лемматизированных слов каждого автора —
    показывает насколько авторы отличаются по лексике"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, (author, text) in enumerate(texts.items()):
        print(f"  Лемматизируем {author}...")
        words = get_meaningful_words(text)
        top20 = Counter(words).most_common(20)
        words_top, counts = zip(*top20)

        axes[idx].barh(words_top[::-1], counts[::-1], color='coral')
        axes[idx].set_title(author, fontsize=12)
        axes[idx].set_xlabel('Частота')

    plt.suptitle('Топ-20 слов каждого автора (лемматизация, без стоп-слов)', fontsize=14)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, '02_top_words.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранён график: {path}")

# ─────────────────────────────────────────
# График 3 — облака слов
# ─────────────────────────────────────────

def plot_wordclouds(texts):
    """Облако слов — наглядно показывает характерную лексику автора
    после лемматизации слова приведены к нормальной форме"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, (author, text) in enumerate(texts.items()):
        print(f"  Облако слов для {author}...")
        words = get_meaningful_words(text)
        word_string = ' '.join(words)

        wc = WordCloud(
            width=600, height=400,
            background_color='white',
            max_words=80,
            collocations=False
        ).generate(word_string)

        axes[idx].imshow(wc, interpolation='bilinear')
        axes[idx].axis('off')
        axes[idx].set_title(author, fontsize=12)

    plt.suptitle('Облака слов по авторам (лемматизация)', fontsize=14)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, '03_wordclouds.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранён график: {path}")

# ─────────────────────────────────────────
# Запуск
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Загружаем тексты...")
    texts = load_texts()

    print_stats(texts)

    print("\nСтроим графики (лемматизация займёт несколько минут)...")
    plot_text_sizes(texts)
    plot_top_words(texts)
    plot_wordclouds(texts)

    print("\nEDA завершён. Графики сохранены в outputs/plots/")