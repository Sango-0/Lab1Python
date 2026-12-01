import pandas as pd

from src import config
df = pd.read_parquet(config.STAGE_FILES["sample"]["typed"])
# Смотрим первые строки
print(df.head())

# Смотрим информацию о таблице
print(df.info())

# Количество строк и столбцов
print(df.shape)