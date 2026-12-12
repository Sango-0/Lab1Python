"""Загрузка очищенного набора в PostgreSQL двумя способами: пакетная вставка и COPY."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import pandas as pd

from src import config, db_load

log = logging.getLogger("db_postgres")

FLAGS = ("population_outlier", "elevation_outlier", "dem_outlier")
INDEX_NAME = "idx_place_modification_date"
TRUNCATE_SQL = "TRUNCATE alternate_name, place, feature_code, feature_class, timezone, country"


def connect():
    """Подключение по реквизитам из .env (в git не хранятся)."""
    import psycopg
    from dotenv import load_dotenv
    load_dotenv(config.ROOT / ".env")
    need = ["PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD"]
    missing = [k for k in need if not os.getenv(k)]
    if missing:
        raise SystemExit(f"В .env не заданы: {', '.join(missing)} (образец: .env.example)")
    return psycopg.connect(host=os.environ["PGHOST"], port=os.environ["PGPORT"],
                           dbname=os.environ["PGDATABASE"], user=os.environ["PGUSER"],
                           password=os.environ["PGPASSWORD"])


def place_rows(df: pd.DataFrame) -> list[tuple]:
    """В PostgreSQL флаги выбросов - boolean, дата - date (строка ГГГГ-ММ-ДД приводится сервером)."""
    d = df.assign(
        modification_date=df["modification_date"].dt.strftime("%Y-%m-%d"),
        **{c: df[c].astype(bool) for c in FLAGS},
    )
    return db_load.rows(*[d[c] for c in db_load.PLACE_COLS])


def table_data(df: pd.DataFrame) -> list[tuple]:
    """(таблица, столбцы, строки) в порядке загрузки: справочники, затем place, затем alternate_name."""
    refs = db_load.reference_tables(df)
    return [
        ("country", ["country_code", "name"], refs["country"]),
        ("feature_class", ["feature_class", "description"], refs["feature_class"]),
        ("timezone", ["timezone"], refs["timezone"]),
        ("feature_code", ["feature_code", "feature_class"], refs["feature_code"]),
        ("place", db_load.PLACE_COLS, place_rows(df)),
        ("alternate_name", ["geonameid", "alternate_name"], db_load.alternate_names(df)),
    ]
def reset(conn) -> None:
    """Пустые таблицы и без индекса: замер не зависит от прошлых запусков."""
    with conn.cursor() as cur:
        cur.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
        cur.execute(TRUNCATE_SQL)
    conn.commit()


def insert_batches(cur, table: str, cols: list[str], data: list[tuple],
                   batch: int = config.BATCH_SIZE) -> None:
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})"
    for i in range(0, len(data), batch):
        cur.executemany(sql, data[i:i + batch])


def copy_stream(cur, table: str, cols: list[str], data: list[tuple]) -> None:
    with cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        for row in data:
            cp.write_row(row)


TABLES = ["country", "feature_class", "timezone", "feature_code", "place", "alternate_name"]


def load(df: pd.DataFrame, conn, method: str) -> dict:
    """Загрузка порциями (CHUNK_ROWS): в памяти нет десятков миллионов кортежей.
    В время входит подготовка порций, как и в db_load.load для SQLite."""
    write = insert_batches if method == "insert" else copy_stream
    reset(conn)
    t0 = time.perf_counter()
    refs = db_load.reference_tables(df)
    ref_specs = [
        ("country", ["country_code", "name"], refs["country"]),
        ("feature_class", ["feature_class", "description"], refs["feature_class"]),
        ("timezone", ["timezone"], refs["timezone"]),
        ("feature_code", ["feature_code", "feature_class"], refs["feature_code"]),
    ]
    with conn.cursor() as cur:
        for table, cols, data in ref_specs:
            write(cur, table, cols, data)
        done = 0
        for part in db_load.chunks(df):          # порция place, затем её альтернативные названия (внешний ключ)
            write(cur, "place", db_load.PLACE_COLS, place_rows(part))
            write(cur, "alternate_name", ["geonameid", "alternate_name"], db_load.alternate_names(part))
            done += len(part)
            log.info("загружено %d из %d строк", done, len(df))
    conn.commit()
    elapsed = time.perf_counter() - t0
    with conn.cursor() as cur:
        cur.execute("ANALYZE")                   # статистика для планировщика (не входит в время загрузки)
        counts = {}
        for table in TABLES:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            counts[table] = cur.fetchone()[0]
        cur.execute("SELECT pg_database_size(current_database())")
        size_mb = cur.fetchone()[0] / 1e6
    conn.commit()
    return {"method": method, "seconds": elapsed, "counts": counts, "db_mb": size_mb}
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Загрузка очищенного набора в PostgreSQL")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sample", action="store_true")
    mode.add_argument("--full", action="store_true")
    p.add_argument("--method", choices=["insert", "copy", "both"], default="both")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    src = config.STAGE_FILES["full" if a.full else "sample"]["clean"]
    if not src.is_file():
        log.error("Нет %s: сначала python -m src.pipeline", src)
        return 1
    df = pd.read_parquet(src)
    import psycopg
    try:
        conn = connect()
    except psycopg.OperationalError as e:
        log.error("Нет подключения к PostgreSQL: %s", str(e).strip())
        return 1
    methods = ["insert", "copy"] if a.method == "both" else [a.method]
    if a.full:
        methods = ["copy"]
    for m in methods:
        res = load(df, conn, m)
        log.info("%s: загружено за %.2f с, база %.1f МБ, строк: %s",
                 m, res["seconds"], res["db_mb"], res["counts"])
        assert res["counts"]["place"] == len(df), "число строк в place не совпало с файлом"
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())