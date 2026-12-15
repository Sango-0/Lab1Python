"""Текстовые признаки и витрина (лабораторная работа 3)."""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import ROOT, PROCESSED_DIR
from src.eda import load_clean, TARGET, DATE_COL, GROUP_COL

PLOTS_DIR = ROOT / "plots"

TEXT_COL = "asciiname"

FEATURES_FILE = PROCESSED_DIR / "features.parquet"
FEATURES_MD = ROOT / "FEATURES.md"
LOAD_COLS = ["geonameid", "name", TEXT_COL, "alternatenames", "latitude", "longitude",
             "population", "elevation", "feature_class", "feature_code", "country_code",
             "admin1_code", "admin2_code", "admin3_code", "admin4_code", "timezone",
             DATE_COL, "dem"]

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
FLAG_WORDS = ["cerro", "hill", "island", "creek", "lake", "quebrada",
              "school", "church", "cemetery"]


def date_features(df):
    d = df[DATE_COL]
    out = pd.DataFrame(index=df.index)
    out["year"] = d.dt.year.astype("int16")
    out["month"] = d.dt.month.astype("int8")
    out["dayofweek"] = d.dt.dayofweek.astype("int8")
    out["is_weekend"] = d.dt.dayofweek >= 5
    out["days_since_start"] = (d - d.min()).dt.days.astype("int32")
    return out


def text_features(df):
    s = df[TEXT_COL].fillna("")
    low = s.str.lower()
    out = pd.DataFrame(index=df.index)
    out["name_len"] = s.str.len().astype("int16")
    out["name_words"] = s.str.count(r"\S+").astype("int8")
    out["has_number"] = s.str.contains(NUMBER)
    out["has_paren"] = s.str.contains(PAREN)
    out["has_abbr"] = s.str.contains(ABBR)
    out["has_diacritics"] = df["name"] != s
    KIND_WORDS = {"relief": ["cerro", "hill", "island"],
              "water": ["creek", "lake", "quebrada"],
              "building": ["school", "church", "cemetery"]}
    for w in FLAG_WORDS:
        out[f"w_{w}"] = low.str.contains(rf"\b{w}\b", regex=True)

    # редкие флаги слов собираем в один категориальный признак
    kind = pd.Series("none", index=df.index)
    for k, words in KIND_WORDS.items():
        kind = kind.mask(out[[f"w_{w}" for w in words]].any(axis=1), k)
    out["name_kind"] = kind.astype("category")

    # обычный bool вместо nullable-типов pandas
    bools = [c for c in out.columns if c.startswith(("has_", "w_"))]
    return out.astype({c: "bool" for c in bools})
def freq_encode(s):
    """Частотное кодирование: доля записей с этим значением (пропуск — своя группа)."""
    codes = pd.Series(s.cat.codes.to_numpy(), index=s.index)
    share = codes.value_counts(normalize=True)
    return codes.map(share).astype("float32")


def group_aggregates(df, group="country_code"):
    """Агрегаты по стране: размер, медианы координат и отклонение записи от них.
    Цель (dem) в агрегатах не участвует."""
    key = pd.Series(df[group].cat.codes.to_numpy(), index=df.index)
    lat_med = df["latitude"].groupby(key).transform("median")
    lon_med = df["longitude"].groupby(key).transform("median")
    out = pd.DataFrame(index=df.index)
    out["country_n"] = key.groupby(key).transform("size").astype("int32")
    out["lat_med_country"] = lat_med.astype("float32")
    out["lat_dev"] = (df["latitude"] - lat_med).astype("float32")
    out["lon_med_country"] = lon_med.astype("float32")
    out["lon_dev"] = (((df["longitude"] - lon_med + 180) % 360) - 180).astype("float32")
    return out
def extra_features(df):
    """Признаки из alternatenames, админ-кодов и elevation (без самих значений высоты)."""
    out = pd.DataFrame(index=df.index)
    alt = df["alternatenames"]
    out["alt_count"] = (alt.str.count(",") + 1).fillna(0).astype("int16")
    out["has_alt"] = alt.notna()
    out["admin_depth"] = (df[["admin1_code", "admin2_code", "admin3_code", "admin4_code"]]
                          .notna().sum(axis=1).astype("int8"))
    out["elevation_known"] = df["elevation"].notna()
    return out


def build_features(df):
    """Витрина признаков (без ключа и цели): категории, дата, агрегаты, текст, числа."""
    parts = [
        pd.DataFrame({
                    "latitude": df["latitude"].astype("float32"),
                    "longitude": df["longitude"].astype("float32"),
                    "population": df["population"].astype("float32"),
                    "population_known": df["population"].notna(),
                }),
        pd.DataFrame({"feature_class": df["feature_class"]}),
        pd.DataFrame({f"{c}_freq": freq_encode(df[c])
                      for c in ["feature_code", "admin1_code", "timezone"]}),
        date_features(df),
        group_aggregates(df),
        text_features(df),
        extra_features(df),
        
    ]
    return pd.concat(parts, axis=1)


def select_features(feat, top_share=0.95, corr_limit=0.9, sample_n=1_000_000):
    """Отбор: убрать почти постоянные столбцы и из пар с |r| > 0.9 оставить один.
    Цель не используется. Оценки по случайной выборке (random_state = 42)."""
    sample = feat.sample(n=min(sample_n, len(feat)), random_state=42)
    dropped = {}

    for c in sample.columns:
        share = sample[c].value_counts(normalize=True, dropna=False).iloc[0]
        if share > top_share:
            dropped[c] = f"одно значение занимает {share:.1%} строк"

    num = [c for c in sample.columns
           if c not in dropped and str(sample[c].dtype) != "category"]
    corr = sample[num].astype("float64").corr().abs()
    for i, a in enumerate(num):
        if a in dropped:
            continue
        for b in num[i + 1:]:
            if b not in dropped and corr.loc[a, b] > corr_limit:
                dropped[b] = f"|r| = {corr.loc[a, b]:.2f} с {a}"

    kept = [c for c in feat.columns if c not in dropped]
    return kept, dropped
DESCRIPTIONS = {
    "latitude": ("исходное", "широта записи"),
    "longitude": ("исходное", "долгота записи"),
    "population": ("исходное", "население (0 заменён на пропуск в лабе 1)"),
    "population_known": ("исходное", "население записи известно"),
    "feature_class": ("категория", "класс объекта GeoNames, 9 значений"),
    "feature_code_freq": ("категория", "доля записей с таким feature_code"),
    "admin1_code_freq": ("категория", "доля записей с таким admin1_code"),
    "timezone_freq": ("категория", "доля записей с таким часовым поясом"),
    "year": ("дата", "год modification_date"),
    "month": ("дата", "месяц modification_date"),
    "dayofweek": ("дата", "день недели modification_date, 0 = понедельник"),
    "is_weekend": ("дата", "последняя правка в субботу или воскресенье"),
    "days_since_start": ("дата", "дней от самой ранней modification_date"),
    "country_n": ("агрегат по группе", "число записей страны"),
    "lat_med_country": ("агрегат по группе", "медиана широты по стране"),
    "lat_dev": ("агрегат по группе", "широта записи минус медиана страны"),
    "lon_med_country": ("агрегат по группе", "медиана долготы по стране (груба для стран через линию смены дат)"),
    "lon_dev": ("агрегат по группе", "долгота минус медиана страны, завёрнутая в [-180; 180]"),
    "name_len": ("текст", "число символов в asciiname"),
    "name_words": ("текст", "число слов в asciiname"),
    "has_number": ("текст", "в названии есть число"),
    "has_paren": ("текст", "в названии есть скобки"),
    "has_abbr": ("текст", "в названии есть сокращение St, Mt, Ft, Pt"),
    "has_diacritics": ("текст", "name отличается от asciiname"),
    "name_kind": ("текст", "тип названия по словам: relief, water, building или none"),
    "alt_count": ("текст", "число альтернативных названий"),
    "has_alt": ("текст", "у записи есть альтернативные названия"),
    "admin_depth": ("таблица", "сколько из admin1–admin4 заполнено"),
    "elevation_known": ("таблица", "у записи известна elevation (само значение не используется)"),
    **{f"w_{w}": ("текст", f"в названии есть слово {w}") for w in FLAG_WORDS},
}


def write_features_md(feat, kept, dropped, path=FEATURES_MD):
    L = ["# FEATURES", "",
         "Витрина `data/processed/features.parquet`: ключ `geonameid`, цель `dem`, затем признаки.",
         "", "## Колонки витрины", "",
         "| Колонка | Тип | Источник | Как получена | Модель |", "|---|---|---|---|---|"]
    for c in kept:
        src, how = DESCRIPTIONS[c]
        L.append(f"| {c} | {feat[c].dtype} | {src} | {how} | да |")
    L += ["", "## Отброшено при отборе", "",
          "| Колонка | Источник | Причина |", "|---|---|---|"]
    for c, why in dropped.items():
        L.append(f"| {c} | {DESCRIPTIONS[c][0]} | {why} |")
    L += ["", "## Исключено из модели как источник утечки", "",
          "- `elevation`: почти дублирует цель dem (r = 0,997), в витрину не входит.",
          "- `dem_outlier`: флаг выброса, посчитан по самой цели, в витрину не входит.",
          "", "## Примечания", "",
          "- Признаки даты отражают кампании массовых правок (рисунки 5 и 15).",
          "- Агрегаты по стране считаются по координатам; агрегатов по цели нет.",
          "- Отбор выполнен на случайной выборке 1 млн строк (random_state = 42)."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    df = load_clean(columns=LOAD_COLS)
    feat = build_features(df)
    kept, dropped = select_features(feat)

    out = feat[kept].copy()
    out.insert(0, "geonameid", df["geonameid"])
    out["dem"] = df["dem"]                       # цель
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FEATURES_FILE, index=False)
    write_features_md(feat, kept, dropped)
    print(f"{FEATURES_FILE.name}: {out.shape}, признаков {len(kept)}, отброшено {len(dropped)}")


if __name__ == "__main__":
    main()