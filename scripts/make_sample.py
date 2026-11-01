"""Формирует отладочный срез из data/raw/allCountries.txt.

Файл читается потоком (строка за строкой, в память не загружается),
исходный файл открывается только на чтение. Выборка - случайная
(reservoir sampling, фиксированный seed), порядок строк сохраняется.

Запуск из корня проекта:
    python scripts/make_sample.py
    python scripts/make_sample.py --size 100000 --seed 1
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config


def make_sample(src: Path, dst: Path, size: int, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    reservoir: list[tuple[int, bytes]] = []
    total = 0
    with open(src, "rb") as f:                    # только чтение
        for i, line in enumerate(f):
            total += 1
            if i < size:
                reservoir.append((i, line))
            else:
                j = rng.randint(0, i)
                if j < size:
                    reservoir[j] = (i, line)
    reservoir.sort(key=lambda t: t[0])            # исходный порядок строк
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as out:
        for _, line in reservoir:
            out.write(line)
    return total, len(reservoir)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", type=Path, default=config.RAW_FILE)
    p.add_argument("--output", type=Path, default=config.SAMPLE_FILE)
    p.add_argument("--size", type=int, default=config.SAMPLE_SIZE)
    p.add_argument("--seed", type=int, default=config.SAMPLE_SEED)
    a = p.parse_args()

    if not a.input.exists():
        print(f"Нет файла: {a.input}", file=sys.stderr)
        return 1
    if a.output.resolve() == a.input.resolve():
        print("Выходной файл не может совпадать с исходным", file=sys.stderr)
        return 1

    total, n = make_sample(a.input, a.output, a.size, a.seed)
    print(f"Прочитано строк: {total:,}; в срезе: {n:,}")
    print(f"Размер исходного файла: {a.input.stat().st_size / 1e6:.1f} МБ")
    print(f"Срез: {a.output} ({a.output.stat().st_size / 1e6:.1f} МБ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
