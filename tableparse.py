import pandas as pd
from pathlib import Path

# === Настройки путей ===
RAW_FILE = Path("data/raw/allCountries.txt")          # исходный файл (не трогаем)
OUTPUT_FILE = Path("data/interim/geonames_structured.parquet")  # куда сохраняем

# Создаём папку, если её нет
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# === Имена колонок (официальные) ===
colnames = [
    "geonameid", "name", "asciiname", "alternatenames",
    "latitude", "longitude", "feature_class", "feature_code",
    "country_code", "cc2", "admin1_code", "admin2_code",
    "admin3_code", "admin4_code", "population", "elevation",
    "dem", "timezone", "modification_date"
]

print("Читаю сырой файл...")

import pandas as pd
from src import config

df = pd.read_csv(config.RAW_FILE, **config.READ_KWARGS)

print(f"Прочитано строк: {len(df):,}")
print("Сохраняю структурированный файл...")

# Сохраняем в удобный формат (Parquet — лучший выбор)
df.to_parquet(OUTPUT_FILE, index=False)

print(f"Готово! Файл создан: {OUTPUT_FILE}")
print(f"Размер файла: {OUTPUT_FILE.stat().st_size / 1024 / 1024:.1f} МБ")