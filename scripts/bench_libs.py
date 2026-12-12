"""Сравнение pandas и polars на одинаковых операциях (таблица 8).

Каждая библиотека запускается в отдельном процессе, чтобы память одной
не влияла на замеры другой. Результат печатается в stdout как JSON.

    python scripts/bench_libs.py --lib pandas
    python scripts/bench_libs.py --lib polars
    python scripts/bench_libs.py --lib polars --parquet data/interim/full_typed.parquet

Время: медиана из REPEATS повторов (после одного прогрева).
Память: прирост RSS процесса над уровнем до операции (отдельный прогон
с фоновым потоком-сэмплером), МБ. Это оценка пика, а не точное значение.
"""
import argparse
import json
import platform
import statistics as st
import sys
import threading
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

PARQUET = config.INTERIM_DIR / "sample_typed.parquet"
REPEATS = 3
DEM_MIN = 500

# Небольшой справочник классов объектов (из DATASET.md, раздел 3)
REF = [
    ("A", "Страна, штат, регион"), ("H", "Водный объект"), ("L", "Парки, зоны"),
    ("P", "Населённый пункт"), ("R", "Дороги, железные дороги"),
    ("S", "Точечные объекты"), ("T", "Горы, холмы"),
    ("U", "Подводные объекты"), ("V", "Лес, растительность"),
]


class PeakMem:
    """Контекст: фоновый поток опрашивает RSS и запоминает максимум."""

    def __enter__(self):
        self.proc = psutil.Process()
        self.base = self.proc.memory_info().rss
        self.peak = self.base
        self._stop = False
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.002)

    def __exit__(self, *exc):
        self._stop = True
        self._th.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.delta_mb = (self.peak - self.base) / 1e6


def measure(f):
    with PeakMem() as pm:   # первый вызов: память меряем, пока аллокатор не накопил свободных блоков;
        f()                 # он же служит прогревом для времени
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return {"time_s": st.median(times), "mem_mb": pm.delta_mb}


def bench_pandas():
    import pandas as pd

    ref = pd.DataFrame(REF, columns=["feature_class", "description"])
    ref["feature_class"] = ref["feature_class"].astype("string")

    def filt(d):
        return d[(d["feature_class"] == "P") & (d["dem"] > DEM_MIN)]

    def group(d):
        return d.groupby("country_code", observed=True)["dem"].median()

    def join(d):
        d = d.assign(feature_class=d["feature_class"].astype("string"))
        return d.merge(ref, on="feature_class", how="left")

    def chain(d):
        x = join(filt(d))
        return group(x).sort_values(ascending=False)

    res = {"Чтение Parquet": measure(lambda: pd.read_parquet(PARQUET))}
    df = pd.read_parquet(PARQUET)
    g = group(df)
    res["Фильтрация"] = measure(lambda: filt(df))
    res["Группировка и агрегирование"] = measure(lambda: group(df))
    res["Сортировка"] = measure(lambda: df.sort_values("dem", ascending=False))
    res["Соединение таблиц"] = measure(lambda: join(df))
    res["Цепочка операций"] = measure(lambda: chain(df))
    res["Чтение + цепочка"] = measure(lambda: chain(pd.read_parquet(PARQUET)))
    return res


def bench_polars():
    import polars as pl

    ref = pl.DataFrame(REF, schema=["feature_class", "description"], orient="row")
    cond = (pl.col("feature_class") == "P") & (pl.col("dem") > DEM_MIN)
    agg = pl.col("dem").median()

    def lazy_chain(lf):
        return (
            lf.filter(cond)
            .with_columns(pl.col("feature_class").cast(pl.String))
            .join(ref.lazy(), on="feature_class", how="left")
            .group_by("country_code").agg(agg)
            .sort("dem", descending=True)
            .collect()
        )

    res = {"Чтение Parquet": measure(lambda: pl.read_parquet(PARQUET))}
    df = pl.read_parquet(PARQUET)
    g = df.group_by("country_code").agg(agg)
    res["Фильтрация"] = measure(lambda: df.filter(cond))
    res["Группировка и агрегирование"] = measure(
        lambda: df.group_by("country_code").agg(agg))
    res["Группировка (ленивый режим)"] = measure(
        lambda: df.lazy().group_by("country_code").agg(agg).collect())
    res["Сортировка"] = measure(lambda: df.sort("dem", descending=True))
    res["Соединение таблиц"] = measure(
        lambda: df.with_columns(pl.col("feature_class").cast(pl.String))
                  .join(ref, on="feature_class", how="left"))
    res["Цепочка операций"] = measure(lambda: lazy_chain(df.lazy()))
    res["Чтение + цепочка"] = measure(
        lambda: lazy_chain(pl.scan_parquet(PARQUET)))
    return res


def env_info(lib):
    if lib == "pandas":
        import pandas
        ver = pandas.__version__
    else:
        import polars
        ver = polars.__version__
    return {
        "lib": lib, "lib_version": ver,
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "rows_file": str(PARQUET.name),
    }


def main():
    global PARQUET
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lib", choices=["pandas", "polars"], required=True)
    p.add_argument("--parquet", type=Path, default=PARQUET,
                   help="Parquet-файл для замеров (по умолчанию типизированный срез)")
    a = p.parse_args()
    PARQUET = a.parquet
    if not PARQUET.exists():
        print(f"Нет файла: {PARQUET}", file=sys.stderr)
        return 1
    res = bench_pandas() if a.lib == "pandas" else bench_polars()
    print(json.dumps({"env": env_info(a.lib), "results": res}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
