"""Проверки шага 13: согласованность, идемпотентность, воспроизводимость.

    python scripts/check_pipeline.py consistency
    python scripts/check_pipeline.py idempotency
    python scripts/check_pipeline.py rebuild            # восстановить interim и processed
    python scripts/check_pipeline.py reproducibility    # удалить, восстановить, сравнить
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config, pipeline
import make_sample          # лежит в scripts/, рядом с этим файлом

SAMPLE_OUT = config.STAGE_FILES["sample"]["clean"]


def compare(a: Path, b: Path) -> bool:
    """Таблицы совпадают построчно: значения, типы, порядок строк."""
    x, y = pd.read_parquet(a), pd.read_parquet(b)
    try:
        pd.testing.assert_frame_equal(x, y, check_exact=True)
    except AssertionError as e:
        print("РАЗЛИЧИЯ:", str(e)[:600])
        return False
    hx = pd.util.hash_pandas_object(x, index=False)
    hy = pd.util.hash_pandas_object(y, index=False)
    print(f"строк: {len(x):,} | совпадающих построчных хешей: {int((hx == hy).sum()):,}")
    return True
def check_consistency() -> bool:
    if not config.NOTEBOOK_SAMPLE_OUT.exists():
        print("Сначала выполните 05_cleaning.ipynb целиком (Restart & Run All)")
        return False
    if pipeline.main(["--sample"]) != 0:
        return False
    ok = compare(config.NOTEBOOK_SAMPLE_OUT, SAMPLE_OUT)
    print("Согласованность:", "OK" if ok else "НЕ СОВПАДАЕТ")
    return ok


def check_idempotency() -> bool:
    pipeline.main(["--sample"])
    first = pd.read_parquet(SAMPLE_OUT)
    pipeline.main(["--sample"])
    second = pd.read_parquet(SAMPLE_OUT)
    try:
        pd.testing.assert_frame_equal(first, second, check_exact=True)
    except AssertionError as e:
        print("РАЗЛИЧИЯ:", str(e)[:600])
        print("Идемпотентность: НЕ СОВПАДАЕТ")
        return False
    print("Идемпотентность: OK, два запуска дали идентичный результат")
    return True
def rebuild() -> None:
    """Одна команда: raw -> срез -> typed -> clean."""
    make_sample.make_sample(config.RAW_FILE, config.SAMPLE_FILE,
                            config.SAMPLE_SIZE, config.SAMPLE_SEED)
    if pipeline.main(["--sample"]) != 0:
        raise SystemExit("Восстановление не удалось, см. logs/cleaning.log")


def wipe(directory: Path) -> None:
    for p in directory.iterdir():
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def check_reproducibility() -> bool:
    if not config.RAW_FILE.exists() or not SAMPLE_OUT.exists():
        print("Нужны data/raw/allCountries.txt и готовый clean_sample.parquet "
              "(сначала python -m src.pipeline --sample)")
        return False
    print("Будет удалено содержимое data/interim и data/processed "
          "(файлы из блокнотов 02-04 тоже; они строятся заново). data/raw не трогается.")
    if input("Продолжить? [y/N] ").strip().lower() != "y":
        return False

    st = config.RAW_FILE.stat()
    raw_before = (st.st_size, st.st_mtime_ns)
    reference = SAMPLE_OUT.with_name("_reference.parquet")
    shutil.copy(SAMPLE_OUT, reference)          # эталон на время проверки

    wipe(config.INTERIM_DIR)
    # processed чистим после копирования эталона
    for p in config.PROCESSED_DIR.iterdir():
        if p != reference:
            shutil.rmtree(p) if p.is_dir() else p.unlink()

    rebuild()

    st = config.RAW_FILE.stat()
    raw_ok = raw_before == (st.st_size, st.st_mtime_ns)
    same = compare(reference, SAMPLE_OUT)
    reference.unlink()
    print("raw не изменён:", raw_ok, "| результат совпадает с эталоном:", same)
    return raw_ok and same


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=["consistency", "idempotency", "rebuild", "reproducibility"])
    a = p.parse_args()
    if a.action == "rebuild":
        rebuild()
        return 0
    ok = {"consistency": check_consistency,
          "idempotency": check_idempotency,
          "reproducibility": check_reproducibility}[a.action]()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
