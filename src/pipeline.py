"""Сквозной запуск очистки GeoNames (все этапы - из src/cleaning.py).

    python -m src.pipeline --sample                 # срез, все этапы
    python -m src.pipeline --full                   # полный набор
    python -m src.pipeline --sample --stage clean   # только очистка
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src import cleaning, config

log = logging.getLogger("pipeline")


class DataError(Exception):
    """Ошибка входных данных или параметров: понятное сообщение, код выхода 1."""


def setup_logging() -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(config.LOG_FILE, encoding="utf-8"),
                  logging.StreamHandler()],
        force=True,
    )


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Конвейер очистки GeoNames")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sample", action="store_true", help="отладочный срез (по умолчанию)")
    mode.add_argument("--full", action="store_true", help="полный набор")
    p.add_argument("--stage", choices=["typed", "clean", "all"], default="all",
                   help="typed: raw -> interim; clean: interim -> processed")
    p.add_argument("--input", type=Path, help="исходный TSV (по умолчанию из config)")
    p.add_argument("--output", type=Path, help="результат очистки (по умолчанию из config)")
    return p.parse_args(argv)
def check_input(path: Path) -> None:
    """Файл существует и в первой строке 19 полей через табуляцию."""
    if not path.is_file():
        raise DataError(f"Нет файла: {path}")
    with open(path, "rb") as f:
        first = f.readline()
    n = first.rstrip(b"\r\n").count(b"\t") + 1
    if n != len(config.COLUMNS):
        raise DataError(f"Неверный формат {path.name}: {n} полей в первой строке, "
                        f"ожидалось {len(config.COLUMNS)} (TSV без заголовка)")


def save_parquet(df: pd.DataFrame, dst: Path) -> None:
    """Запись через временный файл: при сбое не остаётся наполовину записанный результат."""
    if dst.resolve().is_relative_to(config.RAW_DIR.resolve()):
        raise DataError(f"В data/raw писать нельзя: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(dst)
def build_typed(src: Path, dst: Path) -> None:
    check_input(src)
    try:
        df = pd.read_csv(src, **config.READ_KWARGS_TYPED, on_bad_lines="skip")
    except (ValueError, TypeError, pd.errors.ParserError) as e:     # UnicodeDecodeError входит в ValueError
        raise DataError(f"Не удалось прочитать {src.name}: {e}") from e
    with open(src, "rb") as f:
        n_lines = sum(1 for _ in f)
    if n_lines != len(df):
        log.warning("Повреждённых строк пропущено: %d из %d", n_lines - len(df), n_lines)
    save_parquet(df, dst)
    log.info("typed: %s -> %s (%d строк)", src.name, dst.name, len(df))


def run_clean(typed: Path, dst: Path) -> None:
    if not typed.is_file():
        raise DataError(f"Нет {typed.name}: сначала выполните --stage typed")
    df = cleaning.run_all(pd.read_parquet(typed))
    save_parquet(df, dst)
    s = cleaning.stage_summary()
    n0 = s.iloc[0]["rows_before"]
    log.info("clean: строк %d -> %d, потеряно %.3f%%, столбцов 19 -> %d",
             n0, len(df), (1 - len(df) / n0) * 100, df.shape[1])
def main(argv=None) -> int:
    a = parse_args(argv)
    setup_logging()
    mode = "full" if a.full else "sample"
    files = config.STAGE_FILES[mode]
    src = a.input or (config.RAW_FILE if mode == "full" else config.SAMPLE_FILE)
    out = a.output or files["clean"]
    try:
        if a.stage in ("typed", "all"):
            build_typed(src, files["typed"])
        if a.stage in ("clean", "all"):
            run_clean(files["typed"], out)
    except DataError as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
