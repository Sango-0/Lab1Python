"""Диапазоны числовых столбцов на полном файле (чтение по частям).

    python scripts/check_ranges.py [путь_к_файлу]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

COLS = ["geonameid", "population", "elevation", "dem"]
TYPES = [("16 бит (Int16)", -2**15, 2**15 - 1), ("32 бита (Int32)", -2**31, 2**31 - 1),
         ("64 бита (Int64)", -2**63, 2**63 - 1)]


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.RAW_FILE
    lo, hi, n = dict.fromkeys(COLS), dict.fromkeys(COLS), 0
    chunks = pd.read_csv(path, sep="\t", header=None, names=config.COLUMNS, usecols=COLS,
                         dtype={c: "Int64" for c in COLS}, keep_default_na=False,
                         na_values=[""], quoting=3, encoding="utf-8", chunksize=1_000_000)
    for ch in chunks:
        n += len(ch)
        for c in COLS:
            s = ch[c].dropna()
            if s.empty:
                continue
            a, b = int(s.min()), int(s.max())
            lo[c] = a if lo[c] is None else min(lo[c], a)
            hi[c] = b if hi[c] is None else max(hi[c], b)
    print(f"Строк: {n:,}")
    for c in COLS:
        fit = next(name for name, a, b in TYPES if a <= lo[c] and hi[c] <= b)
        print(f"  {c}: min {lo[c]:,}, max {hi[c]:,} -> помещается в {fit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())