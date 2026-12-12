-- country определение

CREATE TABLE country (
    country_code TEXT PRIMARY KEY,
    name         TEXT
);


-- feature_class определение

CREATE TABLE feature_class (
    feature_class TEXT PRIMARY KEY,
    description   TEXT NOT NULL
);


-- timezone определение

CREATE TABLE timezone (
    timezone TEXT PRIMARY KEY
);


-- feature_code определение

CREATE TABLE feature_code (
    feature_code  TEXT PRIMARY KEY,
    feature_class TEXT REFERENCES feature_class (feature_class)
);


-- place определение

CREATE TABLE place (
    geonameid          INTEGER PRIMARY KEY,
    name               TEXT NOT NULL,
    asciiname          TEXT,
    latitude           REAL NOT NULL CHECK (latitude  BETWEEN  -90 AND  90),
    longitude          REAL NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    feature_class      TEXT REFERENCES feature_class (feature_class),
    feature_code       TEXT REFERENCES feature_code  (feature_code),
    country_code       TEXT REFERENCES country       (country_code),
    admin1_code        TEXT,
    admin2_code        TEXT,
    population         INTEGER,
    elevation          INTEGER,
    dem                INTEGER,
    timezone           TEXT REFERENCES timezone (timezone),
    modification_date  TEXT NOT NULL,
    population_outlier INTEGER NOT NULL CHECK (population_outlier IN (0, 1)),
    elevation_outlier  INTEGER NOT NULL CHECK (elevation_outlier  IN (0, 1)),
    dem_outlier        INTEGER NOT NULL CHECK (dem_outlier        IN (0, 1))
);


-- alternate_name определение

CREATE TABLE alternate_name (
    geonameid      INTEGER NOT NULL REFERENCES place (geonameid),
    alternate_name TEXT    NOT NULL,
    PRIMARY KEY (geonameid, alternate_name)
) WITHOUT ROWID;