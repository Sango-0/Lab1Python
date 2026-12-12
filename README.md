# Лабораторная работа №1. Введение в анализ данных и программирование на Python

Анализ и очистка набора данных **GeoNames `allCountries`** (13 483 436 географических объектов, 19 столбцов): типизация, форматы хранения, сравнение pandas и polars, конвейер очистки, загрузка в SQLite и PostgreSQL, соединение со справочником стран.

Данные: [GeoNames](https://www.geonames.org/), лицензия CC BY 4.0. В репозитории данных нет, их нужно скачать отдельно.

Блокнот в Google Colab: https://colab.research.google.com/drive/1-KDGBaS1XNyq8xEALxhX2Hsg4g5_aj0_

## Требования

- Python 3.12.10
- Windows 10 / PowerShell (команды ниже приведены для него); на Linux и macOS отличаются только команды активации окружения и пути
- Для полного набора: 17 ГБ ОЗУ и около 20 ГБ свободного диска; для среза (200 000 строк) достаточно обычного ноутбука
- PostgreSQL 16 (только для шага с PostgreSQL)

## Развёртывание окружения

```
git clone https://github.com/Sango-0/Lab1Python
cd Lab1Python
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```


Альтернативный способ через [poetry](https://python-poetry.org/) (зависимости описаны в `pyproject.toml`, точные версии в `poetry.lock`, пакеты берутся из зеркала PyPI, указанного в `pyproject.toml`):

```
pip install poetry
poetry config virtualenvs.in-project true
poetry install
.venv\Scripts\Activate.ps1
```

Команды запускаются из активированного окружения (`poetry run` не работает, если в пути к проекту есть запятая или другие служебные символы).

## Данные

Скачайте с https://download.geonames.org/export/dump/ файлы `allCountries.zip` (распаковать) и `countryInfo.txt` и положите их в `data/raw/`:

```
data/raw/allCountries.txt
data/raw/countryInfo.txt
```

Файлы в `data/raw/` только читаются, ни одна программа в них не пишет.

## Структура проекта

```
data/raw/        исходные данные (в git не хранятся)
data/interim/    промежуточные файлы (срез, типизированный набор)
data/processed/  результат очистки и базы данных
notebooks/       блокноты 01-06
src/             код: config, cleaning, pipeline, db_load, db_postgres, joining
scripts/         вспомогательные скрипты: срез, проверки, замеры
sql/             схемы баз данных (SQLite, PostgreSQL)
docs/            ER-диаграмма, рисунки таблиц, результаты прогонов (docs/results/)
logs/            журнал очистки (в git не хранится)
DATASET.md       паспорт набора данных
```

Пути и параметры собраны в `src/config.py`.

## Порядок запуска

Все команды выполняются из корня проекта с активированным окружением. Для отладки используйте срез (`--sample`), для итоговых результатов полный набор (`--full`).

**1. Срез 200 000 строк** (случайная выборка, seed = 42):

```
python scripts/make_sample.py
```

**2. Конвейер очистки** (этапы `typed` и `clean`, результат каждого пишется в отдельный файл):

```
python -m src.pipeline --sample
python -m src.pipeline --full
```

Полный набор: типизация около 40 с, очистка около 2 минут, пик памяти около 7 ГБ. Журнал: `logs/cleaning.log`.

**3. Проверки конвейера** (согласованность блокнота и сценария, идемпотентность, воспроизводимость):

```
python scripts/check_pipeline.py consistency
python scripts/check_pipeline.py idempotency
python scripts/check_pipeline.py reproducibility
```

**4. Соединение со справочником стран:**

```
python -m src.joining --full
```

**5. SQLite:**

```
python -m src.db_load --sample
python -m src.db_load --full
python scripts/bench_sqlite.py --db data/processed/geonames_full.sqlite
```

**6. PostgreSQL.** Создайте базу `geonames` и роль, скопируйте `.env.example` в `.env` и впишите реквизиты (файл `.env` в git не хранится), затем создайте таблицы из `sql/schema_postgres.sql`:

```
python -m src.db_postgres --full
python scripts/bench_postgres.py
```

**7. Блокноты** (`notebooks/`): `01_exploration` (знакомство с данными), `02_serialization` (таблица 6, форматы), `03_schema` (таблица 7, типы), `04_pandas_vs_polars` (таблица 8), `05_cleaning` (очистка на срезе), `06_full_checks` (проверки на полном наборе). В блокнотах 02-04 флаг `FULL` переключает срез и полный набор.

## Результаты

Основные результаты полного набора лежат в `docs/results/`: таблицы 6-8 (`table6_full.csv` и др.), журнал очистки, замеры баз данных (таблица 9), итог соединения со справочником. Очистка не удаляет строки: скрытые пропуски (`population` = 0, `dem` = −9999) заменяются на NA, три недопустимых значения заменяются на NA, выбросы помечаются флагами `*_outlier`.

Схема БД в третьей нормальной форме, ER-диаграмма: `docs/er_postgres.png`.