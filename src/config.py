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
    keep_default_na=False,   
    na_values=[""],         
    quoting=3,               
    encoding="utf-8",
)
OPT_DTYPES = {
    "geonameid": "int32",
    "name": "string", "asciiname": "string", "alternatenames": "string",
    "latitude": "float64", "longitude": "float64",
    "feature_class": "category",   
    "feature_code": "category",    
    "country_code": "category",    
    "admin1_code": "category",
    "admin2_code": "category",
    "admin3_code": "category",    
    "timezone": "category",        
    "cc2": "string",
    "admin4_code": "string",      
    "population": "Int64",        
    "elevation": "Int16",         
    "dem": "Int16",                
}
DATE_COLS = ["modification_date"]  
 
READ_KWARGS_TYPED = {**READ_KWARGS, "dtype": OPT_DTYPES, "parse_dates": DATE_COLS}
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "cleaning.log"

AS_OF = "2026-12-01"          # фиксированная дата для проверки дат из будущего

# Результат каждого этапа пишется в отдельный файл (требование методички)
STAGE_FILES = {
    "full":   {"typed": INTERIM_DIR / "full_typed.parquet",
               "clean": PROCESSED_DIR / "clean.parquet"},
    "sample": {"typed": INTERIM_DIR / "sample_typed.parquet",
               "clean": PROCESSED_DIR / "clean_sample.parquet"},
}
NOTEBOOK_SAMPLE_OUT = PROCESSED_DIR / "clean_sample_nb.parquet" 
# --- Базы данных (шаги 14-15) ---
SQL_DIR = ROOT / "sql"
SCHEMA_SQLITE = SQL_DIR / "schema_sqlite.sql"
DB_SQLITE = PROCESSED_DIR / "geonames.sqlite"
BATCH_SIZE = 50_000
DB_SQLITE_FULL = PROCESSED_DIR / "geonames_full.sqlite"
CHUNK_ROWS = 500_000
FEATURE_CLASSES = {
    "A": "Страна, штат, регион", "H": "Водный объект", "L": "Парки, зоны",
    "P": "Населённый пункт", "R": "Дороги, железные дороги",
    "S": "Точечные объекты", "T": "Горы, холмы",
    "U": "Подводные объекты", "V": "Лес, растительность",
}
# --- Соединение со справочником стран ---
COUNTRY_INFO_FILE = RAW_DIR / "countryInfo.txt"
AS_OF = "2026-12-01"