import pandas as pd

df = pd.read_parquet("data/interim/geonames_structured.parquet")

# Смотрим первые строки
print(df.head())

# Смотрим информацию о таблице
print(df.info())

# Количество строк и столбцов
print(df.shape)