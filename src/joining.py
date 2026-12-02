"""Соединение очищенного набора со справочником стран countryInfo.txt (по коду страны)."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src import config

log = logging.getLogger("joining")

COUNTRY_COLUMNS = [
    "iso", "iso3", "iso_numeric", "fips", "country_name", "capital", "area_km2",
    "population", "continent", "tld", "currency_code", "currency_name", "phone",
    "postal_format", "postal_regex", "languages", "geonameid", "neighbours", "fips_equivalent",
]
KEEP = ["iso", "country_name", "continent"]          # что присоединяем к объектам


def read_country_info(path: Path = config.COUNTRY_INFO_FILE) -> pd.DataFrame:
    """Строки с # пропускаются до строки заголовка (#ISO...). Параметр comment='#' нельзя:
    он обрезал бы поля вроде 'AD###' в формате почтового индекса."""
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла: {path}")
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    head = next((i for i, ln in enumerate(lines) if ln.startswith("#ISO")), None)
    if head is None:
        raise ValueError(f"В {path.name} не найдена строка заголовка #ISO")
    df = pd.read_csv(path, sep="\t", header=None, names=COUNTRY_COLUMNS, skiprows=head + 1,
                     dtype="string", keep_default_na=False, na_values=[""],   # NA = Намибия!
                     quoting=3, encoding="utf-8")
    for c in ("iso", "country_name", "capital", "continent"):        # встречаются пробелы по краям
        df[c] = df[c].str.strip()
    return df
def join_countries(df: pd.DataFrame, countries: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Левое соединение place -> страна. Возвращает таблицу и статистику для отчёта."""
    ref = countries[KEEP].rename(columns={"iso": "country_code"})
    ref["country_code"] = ref["country_code"].str.upper()
    key = df["country_code"].astype("string")

    # четыре вопроса перед соединением
    checks = {
        "ключ справочника уникален": bool(ref["country_code"].is_unique),
        "тип ключей одинаков (строка)": True,
        "пробелы/регистр в ключе объектов": int((key.dropna() != key.dropna().str.strip().str.upper()).sum()),
        "вид связи": "многие объекты к одной стране (N:1)",
        "вид соединения": "левое (объекты без страны не теряются)",
    }
    if not checks["ключ справочника уникален"]:
        raise ValueError("Дубликаты кода страны в справочнике: соединение размножит строки")

    out = df.merge(ref, on="country_code", how="left", validate="many_to_one")
    unmatched = out["country_name"].isna()
    no_key = out["country_code"].isna()
    not_found = unmatched & ~no_key
    stats = {
        "строк до": len(df), "строк после": len(out),
        "строк справочника": len(ref),
        "без сопоставления": int(unmatched.sum()),
        "доля без сопоставления, %": round(unmatched.mean() * 100, 4),
        "из них пустой country_code": int(no_key.sum()),
        "из них код не найден в справочнике": int(not_found.sum()),
        "коды не найдены": out.loc[not_found, "country_code"].astype(str).value_counts().to_dict(),
        "стран в справочнике без объектов": int((~ref["country_code"].isin(key.dropna())).sum()),
        "проверки": checks,
    }
    if stats["строк после"] != stats["строк до"]:
        raise ValueError(f"Число строк изменилось: {stats['строк до']} -> {stats['строк после']}")
    return out, stats
def format_report(s: dict) -> str:
    lines = [
        "Соединение объектов со справочником стран (левое, по country_code)",
        f"  строк до / после: {s['строк до']:,} / {s['строк после']:,}",
        f"  строк в справочнике: {s['строк справочника']}",
        f"  без сопоставления: {s['без сопоставления']:,} ({s['доля без сопоставления, %']} %)",
        f"    из них пустой country_code: {s['из них пустой country_code']:,}",
        f"    из них код не найден в справочнике: {s['из них код не найден в справочнике']:,} {s['коды не найдены'] or ''}",
        f"  стран в справочнике без объектов: {s['стран в справочнике без объектов']}",
        "  проверки перед соединением:",
    ]
    lines += [f"    {k}: {v}" for k, v in s["проверки"].items()]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Соединение со справочником стран")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sample", action="store_true")
    mode.add_argument("--full", action="store_true")
    a = p.parse_args(argv)
    src = config.STAGE_FILES["full" if a.full else "sample"]["clean"]
    if not src.is_file():
        print(f"Нет {src}: сначала python -m src.pipeline", file=sys.stderr)
        return 1
    try:
        countries = read_country_info()
    except (FileNotFoundError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    _, stats = join_countries(pd.read_parquet(src), countries)
    print(format_report(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())