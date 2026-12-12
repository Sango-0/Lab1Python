"""Очистка набора GeoNames: по функции на каждый этап.

Все этапы имеют вид  df -> df  и не изменяют переданный DataFrame.
Блокнот и конвейер (src/pipeline.py) вызывают одни и те же функции.
Каждый этап пишет в журнал: строк до/после, удалено, изменено значений.
"""
from __future__ import annotations

import functools
import logging

import numpy as np
import pandas as pd

from src import config

log = logging.getLogger("cleaning")

# --------------------------------------------------------------------------
# Параметры очистки (решения, которые нужно обосновать в отчёте)
# --------------------------------------------------------------------------
HIDDEN_MISSING = {"population": [0], "elevation": [-9999], "dem": [-9999]}
UPPER_COLS = ["feature_class", "feature_code", "country_code"]
STRIP_COLS = ["admin1_code", "admin2_code", "admin3_code", "timezone"]
CATEGORY_MAP: dict[str, dict[str, str]] = {}   # словарь соответствий, напр. {"country_code": {"UK": "GB"}}
RARE_COLS = ["feature_code"]
RARE_MIN_SHARE = 0.0001                        # категории реже 0,01% строк -> "OTHER"
RARE_LABEL = "OTHER"
TEXT_COLS = ["name", "asciiname", "alternatenames"]
VALID_RANGE = {                                # предметные границы значений
    # верхняя граница: население Земли (запись Earth = 8 179 498 879);
# агрегаты (континенты, регионы) допустимы, а 10 млрд у ручья в Канаде - ошибка источника
    "population": (0, 9_000_000_000),
    "elevation": (-11_000, 9_000),
    "dem": (-11_000, 9_000),
}
OUTLIER_COLS = ["population", "elevation", "dem"]
IQR_K = 3.0
Z_THRESHOLD = 4.0

# --------------------------------------------------------------------------
# Журнал этапов
# --------------------------------------------------------------------------
STAGE_LOG: list[dict] = []
_notes: dict = {}


def reset_log() -> None:
    STAGE_LOG.clear()


def note(**kwargs) -> None:
    """Этап сообщает дополнительные сведения (changed=..., любые другие)."""
    _notes.update(kwargs)


def stage(func):
    @functools.wraps(func)
    def wrapper(df, *args, **kwargs):
        _notes.clear()
        n0 = len(df)
        out = func(df, *args, **kwargs)
        rec = {
            "stage": func.__name__,
            "rows_before": n0,
            "rows_after": len(out),
            "removed": n0 - len(out),
            "changed": int(_notes.pop("changed", 0)),
            "details": dict(_notes),
        }
        STAGE_LOG.append(rec)
        log.info("%s: строк %d -> %d, удалено %d, изменено значений %d %s",
                 rec["stage"], n0, len(out), rec["removed"], rec["changed"], rec["details"])
        return out
    return wrapper


def stage_summary() -> pd.DataFrame:
    """Сводка «было - стало» по этапам."""
    s = pd.DataFrame(STAGE_LOG)
    if s.empty:
        return s
    s["share_lost_%"] = (s["removed"] / s["rows_before"] * 100).round(4)
    return s


# --------------------------------------------------------------------------
# Этапы очистки
# --------------------------------------------------------------------------
@stage
def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    new = (pd.Index(df.columns).str.strip().str.lower()
           .str.replace(r"\s+", "_", regex=True)
           .str.replace(r"[^0-9a-z_]", "", regex=True))
    note(changed=int((new != df.columns).sum()))
    return df.set_axis(new, axis=1)


@stage
def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Даты -> datetime; неразобранные значения становятся NaT и считаются."""
    cols = {}
    unparsed = 0
    changed = 0
    for c in config.DATE_COLS:
        if c not in df:
            continue
        parsed = pd.to_datetime(df[c], errors="coerce")
        unparsed += int(parsed.isna().sum() - df[c].isna().sum())
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            changed += len(df)
        cols[c] = parsed
    note(changed=changed, unparsed_dates=unparsed)
    return df.assign(**cols)


@stage
def replace_hidden_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Пустые строки, нули населения и заглушки -9999 -> NA."""
    cols, per_col = {}, {}
    for c in df.select_dtypes("string").columns:
        empty = (df[c].str.strip() == "").fillna(False)
        n = int(empty.sum())
        if n:
            cols[c] = df[c].mask(empty)
            per_col[c] = n
    for c, bad in HIDDEN_MISSING.items():
        if c in df:
            m = df[c].isin(bad)
            n = int(m.sum())
            if n:
                cols[c] = df[c].mask(m)
                per_col[c] = n
    note(changed=sum(per_col.values()), per_column=per_col)
    return df.assign(**cols)


@stage
def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Полные дубликаты и дубликаты по geonameid (остаётся последняя по дате)."""
    n0 = len(df)
    out = df.drop_duplicates()
    n_full = n0 - len(out)
    out = (out.sort_values("modification_date", kind="stable", na_position="first")
              .drop_duplicates("geonameid", keep="last"))
    note(full_duplicates=n_full, key_duplicates=n0 - n_full - len(out))
    return out


@stage
def normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Краевые пробелы, регистр кодов, словарь соответствий."""
    cols, changed = {}, 0
    for c in UPPER_COLS + STRIP_COLS:
        if c not in df:
            continue
        raw = df[c].astype("string")
        t = raw.str.strip()
        if c in UPPER_COLS:
            t = t.str.upper()
        if c in CATEGORY_MAP:
            t = t.replace(CATEGORY_MAP[c])
        n = int((t != raw).fillna(False).sum())
        changed += n
        if n:
            cols[c] = t.astype("category")
    note(changed=changed)
    return df.assign(**cols)


@stage
def group_rare_categories(df: pd.DataFrame, cols=RARE_COLS,
                          min_share: float = RARE_MIN_SHARE) -> pd.DataFrame:
    """Редкие категории объединяются в группу RARE_LABEL."""
    out, changed, grouped = {}, 0, {}
    for c in cols:
        if c not in df:
            continue
        s = df[c]
        vc = s.value_counts()
        rare = vc.index[(vc < min_share * len(s)) & (vc.index != RARE_LABEL)]
        if len(rare) == 0:
            continue
        if RARE_LABEL not in s.cat.categories:
            s = s.cat.add_categories([RARE_LABEL])
        mask = s.isin(rare)
        changed += int(mask.sum())
        grouped[c] = len(rare)
        out[c] = s.mask(mask, RARE_LABEL).cat.remove_unused_categories()
    note(changed=changed, categories_merged=grouped)
    return df.assign(**out)


@stage
def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Текстовые поля: разметка, лишние пробелы, пустые значения -> NA."""
    cols, changed = {}, 0
    for c in TEXT_COLS:
        if c not in df:
            continue
        s = df[c]
        t = (s.str.replace(r"<[^>]+>", "", regex=True)
              .str.replace(r"\s+", " ", regex=True).str.strip())
        t = t.mask((t == "").fillna(False))
        n = int((t != s).fillna(False).sum() + (t.isna() & s.notna()).sum())
        if n:
            cols[c] = t
            changed += n
    note(changed=changed)
    return df.assign(**cols)


@stage
def check_constraints(df: pd.DataFrame, as_of=config.AS_OF) -> pd.DataFrame:
    """Предметные ограничения: координаты, даты не из будущего, диапазоны чисел."""
    as_of = pd.Timestamp(as_of)
    bad_geo = ~(df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180))
    future = (df["modification_date"] > as_of).fillna(False)
    out = df[~(bad_geo | future)]
    cols, changed = {}, 0
    for c, (lo, hi) in VALID_RANGE.items():
        m = ((out[c] < lo) | (out[c] > hi)).fillna(False).astype(bool)
        n = int(m.sum())
        if n:
            cols[c] = out[c].mask(m)
            changed += n
    note(changed=changed, bad_coordinates=int(bad_geo.sum()), future_dates=int(future.sum()))
    return out.assign(**cols)


def _as_float(s: pd.Series, log10: bool) -> pd.Series:
    x = s.astype("float64")
    return np.log10(x.where(x > 0)) if log10 else x


def outlier_report(df: pd.DataFrame, cols=OUTLIER_COLS, iqr_k: float = IQR_K,
                   z_thr: float = Z_THRESHOLD) -> pd.DataFrame:
    """Сравнение двух способов выявления выбросов (IQR и z-оценка)."""
    rows = []
    for c in cols:
        x = _as_float(df[c], log10=(c == "population")).dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        by_iqr = (x < q1 - iqr_k * iqr) | (x > q3 + iqr_k * iqr)
        by_z = ((x - x.mean()) / x.std()).abs() > z_thr
        rows.append({
            "column": c + (" (log10)" if c == "population" else ""),
            "n": len(x), "iqr": int(by_iqr.sum()), "zscore": int(by_z.sum()),
            "both": int((by_iqr & by_z).sum()),
            "only_iqr": int((by_iqr & ~by_z).sum()),
            "only_z": int((~by_iqr & by_z).sum()),
        })
    return pd.DataFrame(rows)


@stage
def flag_outliers(df: pd.DataFrame, cols=OUTLIER_COLS, iqr_k: float = IQR_K,
                  z_thr: float = Z_THRESHOLD) -> pd.DataFrame:
    """Выбросы не удаляются, а помечаются столбцами <имя>_outlier.

    Значение помечается, если его нашёл хотя бы один способ: IQR или z-оценка.
    """
    new, per_col = {}, {}
    for c in cols:
        x = _as_float(df[c], log10=(c == "population"))
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        by_iqr = (x < q1 - iqr_k * iqr) | (x > q3 + iqr_k * iqr)
        by_z = ((x - x.mean()) / x.std()).abs() > z_thr
        flag = (by_iqr | by_z).astype(bool)
        new[f"{c}_outlier"] = flag
        per_col[c] = int(flag.sum())
    note(changed=sum(per_col.values()), flagged_per_column=per_col)
    return df.assign(**new)


@stage
def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Детерминированный порядок строк: сортировка по geonameid."""
    return df.sort_values("geonameid", kind="stable").reset_index(drop=True)


STAGES = (
    normalize_column_names,
    cast_types,
    replace_hidden_missing,
    drop_duplicates,
    normalize_categories,
    group_rare_categories,
    clean_text,
    check_constraints,
    flag_outliers,
    finalize,
)


def run_all(df: pd.DataFrame, stages=STAGES) -> pd.DataFrame:
    reset_log()
    for step in stages:
        df = step(df)
    return df