"""Контрольные запросы к SQLite и замер времени без индекса и с индексом (таблица 9).

    python scripts/bench_sqlite.py
"""
import argparse
import json
import sqlite3
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

REPEATS = 5
DATE_FROM, DATE_TO = "2023-01-01", "2023-12-31"

QUERIES = {
    "1. Подсчёт записей":
        "SELECT COUNT(*) FROM place",
    "2. Агрегирование по стране":
        "SELECT country_code, COUNT(*) AS n, AVG(dem) AS avg_dem "
        "FROM place GROUP BY country_code ORDER BY n DESC",
    "3. Выборка по диапазону дат":
        "SELECT geonameid, name, modification_date FROM place "
        f"WHERE modification_date BETWEEN '{DATE_FROM}' AND '{DATE_TO}'",
}
INDEX_NAME = "idx_place_modification_date"
CREATE_INDEX = f"CREATE INDEX {INDEX_NAME} ON place (modification_date)"


def run(conn, sql: str) -> list:
    return conn.execute(sql).fetchall()


def timeit(conn, sql: str) -> float:
    run(conn, sql)                                  # прогрев (кэш страниц)
    t = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        run(conn, sql)
        t.append(time.perf_counter() - t0)
    return st.median(t)


def plan(conn, sql: str) -> str:
    """Как SQLite выполняет запрос: SCAN = полный перебор, SEARCH ... USING INDEX = по индексу."""
    return "; ".join(r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql))
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db", type=Path, default=config.DB_SQLITE)
    a = p.parse_args()
    if not a.db.is_file():
        print(f"Нет базы: {a.db}. Сначала python -m src.db_load --sample", file=sys.stderr)
        return 1
    conn = sqlite3.connect(a.db)
    conn.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")     # старт всегда «без индекса»
    conn.commit()
    conn.execute("VACUUM") 
    res = {"db_mb": a.db.stat().st_size / 1e6}

    print("Результаты запросов:")
    for name, sql in QUERIES.items():
        rows = run(conn, sql)
        print(f"  {name}: строк в ответе {len(rows):,}", "| первое:", rows[0])
    res["no_index"] = {n: timeit(conn, q) for n, q in QUERIES.items()}
    date_q = QUERIES["3. Выборка по диапазону дат"]
    res["plan_no_index"] = plan(conn, date_q)

    t0 = time.perf_counter()
    conn.execute(CREATE_INDEX)
    conn.commit()
    res["index_build_s"] = time.perf_counter() - t0
    res["with_index_date"] = timeit(conn, date_q)
    res["plan_with_index"] = plan(conn, date_q)
    res["db_mb_with_index"] = a.db.stat().st_size / 1e6
    conn.close()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
