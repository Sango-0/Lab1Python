"""Модели лабораторной работы 3."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
import json

import joblib
from sklearn.inspection import permutation_importance

from src.config import ROOT
from src.config import ROOT
from src.features import FEATURES_FILE, PLOTS_DIR

MODELS_DIR = ROOT / "models"

SAMPLE_N = 50_000
SEED = 42
TARGET = "dem"
CAT_COLS = ["feature_class", "name_kind"]


def load_model_data():
    """50 000 случайных записей с известным dem: признаки X и цель y."""
    df = pd.read_parquet(FEATURES_FILE)
    df = (df[df[TARGET].notna()]
          .sample(n=SAMPLE_N, random_state=SEED).reset_index(drop=True))
    feature_cols = [c for c in df.columns if c not in ("geonameid", TARGET)]
    return df[feature_cols].copy(), df[TARGET].astype("float64"), feature_cols


def split_data(X, y):
    """Случайное разбиение 80/20."""
    return train_test_split(X, y, test_size=0.2, random_state=SEED)
def make_prep(X):
    """Масштабирование числовых и one-hot категориальных столбцов."""
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def build_models(X):
    """Три модели для регрессии и три для классификации (baseline, линейная, деревья)."""
    forest = dict(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    reg = {
        "Baseline": DummyRegressor(strategy="median"),
        "Линейная": Pipeline([("prep", make_prep(X)), ("model", Ridge(alpha=1.0))]),
        "Деревья": Pipeline([("prep", make_prep(X)),
                             ("model", RandomForestRegressor(**forest))]),
    }
    clf = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Линейная": Pipeline([("prep", make_prep(X)),
                              ("model", LogisticRegression(max_iter=1000))]),
        "Деревья": Pipeline([("prep", make_prep(X)),
                             ("model", RandomForestClassifier(**forest))]),
    }
    return reg, clf


def evaluate(models, X_train, y_train, X_test, y_test, task):
    """Кросс-валидация (5 блоков) на обучающей части и метрики на тесте."""
    rows, fitted = [], {}
    for name, model in models.items():
        if task == "reg":
            cv = -cross_val_score(model, X_train, y_train, cv=5,
                                  scoring="neg_mean_absolute_error")
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            test = mean_absolute_error(y_test, pred)
            extra = {"RMSE": root_mean_squared_error(y_test, pred),
                     "R2": r2_score(y_test, pred)}
        else:
            cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro")
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            test = f1_score(y_test, pred, average="macro")
            extra = {"accuracy": accuracy_score(y_test, pred)}
        rows.append({"model": name, "cv_mean": cv.mean(), "cv_std": cv.std(),
                     "test": test, **extra})
        fitted[name] = model
    return pd.DataFrame(rows).set_index("model"), fitted
DEPTHS = [1, 2, 4, 8, 16, None]


def overfit_curve(X_train, y_train, X_test, y_test, depths=DEPTHS):
    """MAE дерева решений на обучающей и тестовой части для разных глубин."""
    rows = []
    for d in depths:
        model = Pipeline([("prep", make_prep(X_train)),
                          ("model", DecisionTreeRegressor(max_depth=d, random_state=SEED))])
        model.fit(X_train, y_train)
        rows.append({
            "depth": "без ограничения" if d is None else d,
            "train": mean_absolute_error(y_train, model.predict(X_train)),
            "test": mean_absolute_error(y_test, model.predict(X_test)),
        })
    return pd.DataFrame(rows).set_index("depth")


def plot_overfit(table, path):
    """Рисунок 18: ошибка дерева на обучении и на тесте по глубине."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    xs = list(range(len(table)))
    ax.plot(xs, table["train"], marker="o", label="обучающая часть")
    ax.plot(xs, table["test"], marker="o", color="#e45756", label="тестовая часть")
    ax.set_xticks(xs)
    ax.set_xticklabels(table.index.astype(str))
    ax.set(title="Переобучение дерева решений", xlabel="глубина дерева", ylabel="MAE, м")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig
def permutation_table(model, X_test, y_test, scoring):
    """Перестановочная важность на тесте, по убыванию."""
    r = permutation_importance(model, X_test, y_test, n_repeats=5,
                               random_state=SEED, scoring=scoring, n_jobs=-1)
    table = pd.DataFrame({"feature": X_test.columns,
                          "importance": r.importances_mean,
                          "std": r.importances_std})
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_importance(imp_reg, imp_clf, path, n=10):
    """Рисунок 19: десять самых важных признаков двух моделей."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, imp, title, label in [
            (axes[0], imp_reg, "Регрессия", "рост MAE, м"),
            (axes[1], imp_clf, "Классификация", "падение F1 macro")]:
        top = imp.head(n)[::-1]
        ax.barh(top["feature"], top["importance"], xerr=top["std"])
        ax.set(title=title, xlabel=label)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig


def write_importance(table, path, n=10):
    rows = [{"feature": f, "importance": float(v)}
            for f, v in zip(table["feature"][:n], table["importance"][:n])]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    X, y, feature_cols = load_model_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    median_train = float(y_train.median())
    yc_train = (y_train > median_train).astype(int)
    yc_test = (y_test > median_train).astype(int)

    reg_models, clf_models = build_models(X_train)
    reg = reg_models["Деревья"].fit(X_train, y_train)
    clf = clf_models["Деревья"].fit(X_train, yc_train)
    print("регрессия, MAE на тесте:", round(mean_absolute_error(y_test, reg.predict(X_test)), 1))
    print("классификация, F1 macro на тесте:",
          round(f1_score(yc_test, clf.predict(X_test), average="macro"), 3))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(reg, MODELS_DIR / "regressor.joblib", compress=3)
    joblib.dump(clf, MODELS_DIR / "classifier.joblib", compress=3)

    imp_reg = permutation_table(reg, X_test, y_test, "neg_mean_absolute_error")
    imp_clf = permutation_table(clf, X_test, yc_test, "f1_macro")
    write_importance(imp_reg, MODELS_DIR / "importance.json")
    write_importance(imp_clf, MODELS_DIR / "importance_classifier.json")
    (MODELS_DIR / "meta.json").write_text(json.dumps(
        {"dem_median_train": median_train, "features": feature_cols,
         "sample_size": SAMPLE_N, "random_state": SEED},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("сохранено в", MODELS_DIR)


if __name__ == "__main__":
    main()