
"""Загрузка очищенного набора в SQLite: справочники -> place -> alternate_name."""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import time

import pandas as pd

from src import config, joining

log = logging.getLogger("db_load")

# порядок загрузки: сначала справочники, потом основная таблица, потом зависимая от неё
TABLES_LOAD_ORDER = ["country", "feature_class", "timezone", "feature_code", "place", "alternate_name"]


def py(s: pd.Series) -> list:
    """Столбец -> список обычных значений Python; NA -> None."""
    return s.astype(object).where(s.notna(), None).tolist()


def rows(*cols: pd.Series) -> list[tuple]:
    return list(zip(*[py(c) for c in cols]))


def insert(conn, sql: str, data: list[tuple], batch: int = config.BATCH_SIZE) -> None:
    for i in range(0, len(data), batch):
        conn.executemany(sql, data[i:i + batch])
def country_names() -> dict[str, str]:
    """Код -> название страны из countryInfo.txt (если файла нет, названия остаются пустыми)."""
    if not config.COUNTRY_INFO_FILE.is_file():
        log.warning("Нет %s: country.name останется пустым", config.COUNTRY_INFO_FILE.name)
        return {}
    ci = joining.read_country_info()
    return {c: str(n) for c, n in zip(ci["iso"], ci["country_name"]) if pd.notna(n)}


def country_names() -> dict[str, str]:
    """Код -> название страны из countryInfo.txt (если файла нет, названия остаются пустыми)."""
    if not config.COUNTRY_INFO_FILE.is_file():
        log.warning("Нет %s: country.name останется пустым", config.COUNTRY_INFO_FILE.name)
        return {}
    ci = joining.read_country_info()
    return {c: str(n) for c, n in zip(ci["iso"], ci["country_name"]) if pd.notna(n)}


def reference_tables(df: pd.DataFrame) -> dict[str, list[tuple]]:
    names = country_names()
    fc = (df.dropna(subset=["feature_code", "feature_class"])
            .query("feature_code != 'OTHER'")
            .drop_duplicates("feature_code")[["feature_code", "feature_class"]])
    codes = rows(fc["feature_code"], fc["feature_class"])
    known = {c for c, _ in codes}
    for c in df["feature_code"].dropna().astype(str).unique():
        if c not in known:                      # OTHER и коды, у которых нигде нет класса
            codes.append((c, None))
    return {
        "country": [(c, names.get(c)) for c in sorted(df["country_code"].dropna().astype(str).unique())],
        "feature_class": sorted(config.FEATURE_CLASSES.items()),
        "timezone": [(t,) for t in sorted(df["timezone"].dropna().astype(str).unique())],
        "feature_code": codes,
    }


def alternate_names(df: pd.DataFrame) -> list[tuple]:
    """Список через запятую -> по одному названию в строке."""
    a = df[["geonameid", "name", "alternatenames"]].dropna(subset=["alternatenames"])
    a = a.assign(alternate_name=a["alternatenames"].str.split(",")).explode("alternate_name")
    a["alternate_name"] = a["alternate_name"].str.strip()
    a = a[a["alternate_name"].notna() & (a["alternate_name"] != "") & (a["alternate_name"] != a["name"])]
    a = a.drop_duplicates(["geonameid", "alternate_name"])
    return rows(a["geonameid"], a["alternate_name"])


PLACE_COLS = ["geonameid", "name", "asciiname", "latitude", "longitude", "feature_class",
              "feature_code", "country_code", "admin1_code", "admin2_code", "population",
              "elevation", "dem", "timezone", "modification_date",
              "population_outlier", "elevation_outlier", "dem_outlier"]


def place_rows(df: pd.DataFrame) -> list[tuple]:
    d = df.assign(
        modification_date=df["modification_date"].dt.strftime("%Y-%m-%d"),
        **{c: df[c].astype("int8") for c in ("population_outlier", "elevation_outlier", "dem_outlier")},
    )
    return rows(*[d[c] for c in PLACE_COLS])
def connect(path=config.DB_SQLITE) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not set(TABLES_LOAD_ORDER) <= have:
        conn.executescript(config.SCHEMA_SQLITE.read_text(encoding="utf-8"))
    return conn


def reset(conn: sqlite3.Connection) -> None:
    """Пустая база без индексов и лишних страниц: замер загрузки не зависит от прошлых запусков."""
    for t in reversed(TABLES_LOAD_ORDER):
        conn.execute(f"DELETE FROM {t}")
    conn.commit()
    for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL").fetchall():
        conn.execute(f'DROP INDEX "{name}"')
    conn.commit()
    conn.execute("VACUUM")

def chunks(df: pd.DataFrame, size: int = config.CHUNK_ROWS):
    """Режем таблицу на порции, чтобы списки кортежей Python не занимали гигабайты."""
    for i in range(0, len(df), size):
        yield df.iloc[i:i + size]
def load(df: pd.DataFrame, conn: sqlite3.Connection) -> dict:
    reset(conn)
    t0 = time.perf_counter()                 # замеряем только саму загрузку
    refs = reference_tables(df)
    with conn:
        insert(conn, "INSERT INTO country VALUES (?, ?)", refs["country"])
        insert(conn, "INSERT INTO feature_class VALUES (?, ?)", refs["feature_class"])
        insert(conn, "INSERT INTO timezone VALUES (?)", refs["timezone"])
        insert(conn, "INSERT INTO feature_code VALUES (?, ?)", refs["feature_code"])
        place_sql = (f"INSERT INTO place ({', '.join(PLACE_COLS)}) "
                     f"VALUES ({', '.join('?' * len(PLACE_COLS))})")
        done = 0
        for part in chunks(df):             # сначала place порции, потом её альтернативные названия (внешний ключ)
            insert(conn, place_sql, place_rows(part))
            insert(conn, "INSERT INTO alternate_name VALUES (?, ?)", alternate_names(part))
            done += len(part)
            log.info("загружено %d из %d строк", done, len(df))
    elapsed = time.perf_counter() - t0
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES_LOAD_ORDER}
    return {"seconds": elapsed, "counts": counts}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Загрузка очищенного набора в SQLite")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sample", action="store_true")
    mode.add_argument("--full", action="store_true")
    a = p.parse_args(argv)
    src = config.STAGE_FILES["full" if a.full else "sample"]["clean"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not src.is_file():
        log.error("Нет %s: сначала python -m src.pipeline", src)
        return 1
    df = pd.read_parquet(src)
    db_path = config.DB_SQLITE_FULL if a.full else config.DB_SQLITE
    conn = connect(db_path)
    res = load(df, conn)
    log.info("Загружено за %.2f с: %s", res["seconds"], res["counts"])
    assert res["counts"]["place"] == len(df), "число строк в place не совпало с файлом"
    log.info("Размер базы: %.1f МБ", db_path.stat().st_size / 1e6)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
