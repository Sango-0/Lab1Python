"""Пути и схема чтения GeoNames allCountries.txt (TSV без заголовка)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"

RAW_FILE = RAW_DIR / "allCountries.txt"
SAMPLE_FILE = INTERIM_DIR / "allCountries_sample.txt"

SAMPLE_SIZE = 200_000
SAMPLE_SEED = 42

COLUMNS = [
    "geonameid", "name", "asciiname", "alternatenames",
    "latitude", "longitude", "feature_class", "feature_code",
    "country_code", "cc2", "admin1_code", "admin2_code",
    "admin3_code", "admin4_code", "population", "elevation",
    "dem", "timezone", "modification_date",
]

# Первичная схема для разведки (шаг 7): коды остаются строками,
# чтобы не потерять ведущие нули ("02") и страну "NA" (Намибия).
# Оптимизированную схему (category и т.д.) сделаешь на шаге 10.
RAW_DTYPES = {
    "geonameid": "Int64",
    "name": "string", "asciiname": "string", "alternatenames": "string",
    "latitude": "float64", "longitude": "float64",
    "feature_class": "string", "feature_code": "string",
    "country_code": "string", "cc2": "string",
    "admin1_code": "string", "admin2_code": "string",
    "admin3_code": "string", "admin4_code": "string",
    "population": "Int64", "elevation": "Int64", "dem": "Int64",
    "timezone": "string", "modification_date": "string",
}

READ_KWARGS = dict(
    sep="\t",
    header=None,
    names=COLUMNS,
    dtype=RAW_DTYPES,
    keep_default_na=False,   # "NA" не должен стать пропуском
    na_values=[""],          # пропуск = только пустая строка
    quoting=3,               # csv.QUOTE_NONE: кавычки в названиях - обычные символы
    encoding="utf-8",
)
