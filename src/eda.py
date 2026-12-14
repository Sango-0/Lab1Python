"""Функции разведочного анализа (лабораторная работа 2)."""
import pandas as pd
import time
import numpy as np


from src.config import STAGE_FILES

CLEAN_FILE = STAGE_FILES["full"]["clean"]

# Имена столбцов фиксируем один раз: лабораторная 3 их не переименовывает
TARGET = "dem"
DATE_COL = "modification_date"
GROUP_COL = "feature_class"


def load_clean(columns=None):
    """Читает clean.parquet; columns ограничивает набор столбцов."""
    return pd.read_parquet(CLEAN_FILE, columns=columns)
def summarize_target(series):
    """Сводка для таблицы 1: возвращает таблицу «показатель – значение»."""
    s = series.dropna().astype("float64")   # float64, чтобы не упереться в границы int16
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    mean = s.mean()

    # скошенность только называем: среднее правее медианы – хвост вправо
    if mean > med:
        skew = "вправо"
    elif mean < med:
        skew = "влево"
    else:
        skew = "симметрично"

    return pd.Series({
        "Число наблюдений": len(s),
        "Число пропусков": int(series.isna().sum()),
        "Минимум": s.min(),
        "Первый квартиль": q1,
        "Медиана": med,
        "Среднее": mean,
        "Третий квартиль": q3,
        "Максимум": s.max(),
        "Скошенность": skew,
    }, name="Значение")
def monthly_series(df):
    """Ряд по месяцам: число записей, медиана и среднее цели.

    resample строит полный календарь от минимальной до максимальной даты,
    поэтому пустые месяцы остаются в ряду со счётчиком 0.
    """
    s = df.set_index(DATE_COL)[TARGET].astype("float64")
    g = s.resample("MS")        # MS = первое число месяца
    return pd.DataFrame({
        "records": g.size(),    # все записи периода, в том числе с пропуском dem
        "median": g.median(),   # у пустого месяца будет NaN, а не 0
        "mean": g.mean(),
    })
def group_stats(df):
    """Агрегаты по группам для таблицы 3.

    Записи без класса выделяем в отдельную строку «не указан»,
    чтобы они не пропали из таблицы.
    """
    g = df[GROUP_COL].cat.add_categories("не указан").fillna("не указан")
    d = df[TARGET].astype("float64")

    res = d.groupby(g, observed=True).agg(
        count="size",      # все записи группы, в том числе с пропуском dem
        median="median",   # медиана и среднее считаются по непустым dem
        mean="mean",
    )
    res["na_share"] = d.isna().groupby(g, observed=True).mean()
    return res.sort_values("count", ascending=False)
def merged_groups(df, threshold=0.01):
    """Метки групп с объединением редких (доля < threshold) в «прочие».

    Возвращает метки и список слитых категорий, чтобы записать их в блокнот.
    """
    g = df[GROUP_COL].astype("string").fillna("не указан")
    share = g.value_counts(normalize=True)
    rare = share[share < threshold].index.tolist()
    return g.where(~g.isin(rare), "прочие"), rare
def pivot_median(df, order):
    """Сводная таблица: строки – группы, столбцы – годы, ячейка – медиана цели.

    Пустая ячейка (NaN) означает отсутствие значений dem в этой паре,
    её не заменяем нулём: нулевая медиана – это другой факт.
    """
    g = df[GROUP_COL].astype("string").fillna("не указан")
    year = df[DATE_COL].dt.year
    d = df[TARGET].astype("float64")

    table = d.groupby([g, year]).median().unstack()
    return table.reindex(order)      # порядок строк как в таблице 3
def mask_iqr(series, k=1.5):
    """Маска по межквартильному правилу: граница в k размахах от Q1 и Q3.

    Возвращает маску той же длины, что и таблица (True у отмеченной строки),
    число отмеченных строк и границы интервала.
    """
    s = series.astype("float64")
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    mask = (s < lo) | (s > hi)          # у пропуска сравнение даёт False
    return mask, int(mask.sum()), (lo, hi)


def mask_z(series, limit=3.0):
    """Маска по z-оценке: |z| > limit. Возвращает маску, число строк и (среднее, std)."""
    s = series.astype("float64")
    mean, std = s.mean(), s.std()
    mask = ((s - mean) / std).abs() > limit
    return mask, int(mask.sum()), (mean, std)


def mean_loop(values):
    """Среднее циклом Python: пропуск (NaN) не равен самому себе."""
    total = 0.0
    count = 0
    for value in values:
        if value == value:
            total += float(value)
            count += 1
    return total / count


def mean_numpy(values):
    """То же среднее средствами numpy."""
    array = np.asarray(values, dtype="float64")
    return float(np.nanmean(array))


def median_seconds(func, values):
    """Первый прогон разогревает кэш и не входит в результат; медиана трёх повторов."""
    func(values)
    marks = []
    for _ in range(3):
        started = time.perf_counter()
        func(values)
        marks.append(time.perf_counter() - started)
    marks.sort()
    return marks[1]