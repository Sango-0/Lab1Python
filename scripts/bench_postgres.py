"""Контрольные запросы к PostgreSQL и замер времени без индекса и с индексом (таблица 9).

    python scripts/bench_postgres.py
"""
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import db_postgres
import bench_sqlite as bs          # те же запросы и число повторов, что для SQLite


def timeit(cur, sql: str) -> float:
    cur.execute(sql)
    cur.fetchall()                                  # прогрев
    t = []
    for _ in range(bs.REPEATS):
        t0 = time.perf_counter()
        cur.execute(sql)
        cur.fetchall()
        t.append(time.perf_counter() - t0)
    return st.median(t)


def plan(cur, sql: str) -> str:
    cur.execute("EXPLAIN " + sql)
    return " | ".join(r[0].strip() for r in cur.fetchall()[:3])


def size_mb(cur) -> float:
    cur.execute("SELECT pg_database_size(current_database())")
    return cur.fetchone()[0] / 1e6


def main() -> int:
    conn = db_postgres.connect()
    cur = conn.cursor()
    cur.execute(f"DROP INDEX IF EXISTS {bs.INDEX_NAME}")
    conn.commit()
    cur.execute("ANALYZE")
    res = {"db_mb": size_mb(cur)}

    print("Результаты запросов:")
    for name, sql in bs.QUERIES.items():
        cur.execute(sql)
        rows = cur.fetchall()
        print(f"  {name}: строк в ответе {len(rows):,}", "| первое:", rows[0])
    res["no_index"] = {n: timeit(cur, q) for n, q in bs.QUERIES.items()}
    date_q = bs.QUERIES["3. Выборка по диапазону дат"]
    res["plan_no_index"] = plan(cur, date_q)

    t0 = time.perf_counter()
    cur.execute(bs.CREATE_INDEX)
    conn.commit()
    res["index_build_s"] = time.perf_counter() - t0
    cur.execute("ANALYZE place")
    res["with_index_date"] = timeit(cur, date_q)
    res["plan_with_index"] = plan(cur, date_q)
    res["db_mb_with_index"] = size_mb(cur)
    conn.close()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())