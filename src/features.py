"""Текстовые признаки и витрина (лабораторная работа 3)."""
import re
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import ROOT

PLOTS_DIR = ROOT / "plots"
import numpy as np
import pandas as pd

from src.eda import load_clean, TARGET, DATE_COL, GROUP_COL

TEXT_COL = "asciiname"

NUMBER = re.compile(r"\d+")
ABBR = re.compile(r"\b(?:st|mt|ft|pt)\b\.?", re.I)
PAREN = re.compile(r"\([^)]*\)")
TOKEN = re.compile(r"[a-z]+")

# предлоги и артикли основных языков наборa; слова-типы (river, mount, lake) не убираем
STOP = {"the", "of", "and", "de", "la", "le", "el", "los", "las", "del", "des",
        "du", "da", "do", "di", "den", "der", "die", "das", "van", "von", "al",
        "en", "et", "y", "e", "i", "a", "o", "no", "sa", "na", "ne"}


def normalize(text):
    """Нижний регистр, без знаков препинания, пробелы схлопнуты."""
    t = text.lower().replace("ё", "е")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokens(text):
    """Токены: только буквы, без стоп-слов и слов из 1–2 букв."""
    return [w for w in TOKEN.findall(normalize(text))
            if w not in STOP and len(w) > 2]
def count_words(texts):
    """Частотный словарь слов и биграмм (пары соседних токенов)."""
    freq, pairs = Counter(), Counter()
    for text in texts:
        words = tokens(text)
        freq.update(words)
        pairs.update(zip(words, words[1:]))
    return freq, pairs


def top_table(freq, pairs, n=5):
    """Первые n слов и биграмм для таблицы 6."""
    w, b = freq.most_common(n), pairs.most_common(n)
    return pd.DataFrame({
        "Ранг": range(1, n + 1),
        "Слово": [x for x, _ in w], "Частота слова": [c for _, c in w],
        "Биграмма": [" ".join(x) for x, _ in b], "Частота биграммы": [c for _, c in b],
    })


def word_share_by_year(df, words, min_n=1000):
    """Доля записей года, в названии которых есть слово. Годы с n < min_n пропускаем."""
    low = df[TEXT_COL].str.lower()
    year = df[DATE_COL].dt.year
    shares = pd.DataFrame({w: low.str.contains(rf"\b{w}\b", regex=True).groupby(year).mean()
                           for w in words})
    return shares[year.value_counts().reindex(shares.index) >= min_n]


def plot_word_share(shares, path):
    """Рисунок 15: доля записей со словом по годам последней правки."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for w in shares.columns:
        ax.plot(shares.index, shares[w] * 100, marker="o", ms=3, label=w)
    ax.set(title="Доля записей со словом в названии по годам последней правки",
           xlabel="год", ylabel="доля записей, %")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig


def tfidf_top_words(df, groups, n=5, min_df=20, max_features=20000):
    """Слова с наибольшим превышением среднего TF-IDF внутри класса над средним по набору."""
    vec = TfidfVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None,
                          min_df=min_df, max_features=max_features)
    X = vec.fit_transform(df[TEXT_COL])
    vocab = np.array(vec.get_feature_names_out())
    overall = np.asarray(X.mean(axis=0)).ravel()
    result = {}
    for g in groups:
        mask = (df[GROUP_COL] == g).to_numpy()
        inside = np.asarray(X[mask].mean(axis=0)).ravel()
        result[g] = list(vocab[np.argsort(inside - overall)[::-1][:n]])
    return result