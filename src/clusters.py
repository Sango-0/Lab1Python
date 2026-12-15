"""Кластеризация (лабораторная работа 3)."""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from src.eda import CLEAN_FILE
from src.features import FEATURES_FILE, PLOTS_DIR

SAMPLE_N = 50_000
SEED = 42
TARGET = "dem"
CATEGORY_COLS = ["feature_class", "name_kind"]


def load_sample():
    """Случайные 50 000 строк витрины."""
    df = pd.read_parquet(FEATURES_FILE)
    return df.sample(n=SAMPLE_N, random_state=SEED).reset_index(drop=True)


def numeric_columns(df):
    """Признаки для кластеризации: без ключа, цели и категориальных столбцов."""
    skip = {"geonameid", TARGET, *CATEGORY_COLS}
    return [c for c in df.columns if c not in skip]


def scaled_matrix(df, cols):
    return StandardScaler().fit_transform(df[cols].astype("float64"))


def kmeans_scan(X, ks=range(2, 11)):
    """Инерция и силуэт для k от 2 до 10 (силуэт на 10 000 точек)."""
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels, sample_size=10_000, random_state=SEED)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": score})
    return pd.DataFrame(rows).set_index("k")


def plot_elbow(scan, path):
    """Рисунок 16: локоть и силуэт."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(scan.index, scan["inertia"], marker="o")
    axes[0].set(title="Метод локтя", xlabel="число кластеров k", ylabel="инерция")
    axes[1].plot(scan.index, scan["silhouette"], marker="o", color="#e45756")
    axes[1].set(title="Силуэт", xlabel="число кластеров k", ylabel="силуэт")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig
MIN_SAMPLES = 20      # число признаков + 1, задано до расчёта


def kth_distances(X, k=MIN_SAMPLES):
    """Расстояние от каждой точки до её k-го соседа (сама точка — первый)."""
    dist, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return dist[:, -1]


def dbscan_scan(X, eps_values, min_samples=MIN_SAMPLES):
    """Число кластеров, доля шума и силуэт без шума для набора eps."""
    rows = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        mask = labels != -1
        n_clusters = len(set(labels[mask]))
        score = np.nan
        if n_clusters >= 2:
            score = silhouette_score(X[mask], labels[mask],
                                     sample_size=min(10_000, int(mask.sum())),
                                     random_state=SEED)
        rows.append({"eps": round(float(eps), 2), "clusters": n_clusters,
                     "noise": 1 - mask.mean(), "silhouette": score})
    return pd.DataFrame(rows).set_index("eps")
def fit_kmeans(X, k=4):
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    return model, model.fit_predict(X)


def plot_pca(X, labels, path):
    """Рисунок 17: проекция на две главные компоненты, цвет = кластер."""
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X)
    share = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for k in sorted(set(labels)):
        m = labels == k
        ax.scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.4, label=f"кластер {k}")
    ax.set(title=f"PCA: две компоненты объясняют {share.sum():.1%} дисперсии",
           xlabel=f"PC1 ({share[0]:.1%})", ylabel=f"PC2 ({share[1]:.1%})")
    ax.legend(markerscale=4)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig, float(share.sum())


def cluster_passport(df, X, cols, labels, top=5):
    """Размер, самые отличительные признаки и медиана цели по кластерам."""
    z = pd.DataFrame(X, columns=cols)
    z["cluster"] = labels
    means = z.groupby("cluster").mean()        # общее среднее после стандартизации = 0
    rows = []
    for k in means.index:
        dev = means.loc[k]
        best = dev.abs().sort_values(ascending=False).head(top).index
        feats = "; ".join(f"{c} {'выше' if dev[c] > 0 else 'ниже'} среднего ({dev[c]:+.2f})"
                          for c in best)
        rows.append({"cluster": k, "size_pct": (labels == k).mean() * 100,
                     "features": feats,
                     "median_dem": df.loc[labels == k, TARGET].median()})
    return pd.DataFrame(rows).set_index("cluster")


def nearest_records(X, labels, model, n=3):
    """Номера строк выборки, ближайших к центру каждого кластера."""
    result = {}
    for k in range(model.n_clusters):
        members = np.where(labels == k)[0]
        d = np.linalg.norm(X[members] - model.cluster_centers_[k], axis=1)
        result[k] = members[np.argsort(d)[:n]]
    return result


def record_names(ids):
    """Названия, класс и страна записей по geonameid из clean.parquet."""
    return pd.read_parquet(CLEAN_FILE,
                           columns=["geonameid", "name", "feature_class", "country_code"],
                           filters=[("geonameid", "in", [int(i) for i in ids])])