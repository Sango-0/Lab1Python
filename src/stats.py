"""Статистика лабораторной работы 3."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config import ROOT
from itertools import combinations
import seaborn as sns
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests
PLOTS_DIR = ROOT / "plots"
from scipy.stats import mannwhitneyu
from statsmodels.stats.proportion import proportions_ztest
from src.eda import TARGET, GROUP_COL, DATE_COL, load_clean


def load_target():
    """Значения dem без пропусков в виде numpy float64."""
    s = load_clean(columns=[TARGET])[TARGET]
    return s.dropna().astype("float64").to_numpy()
def describe_target(values):
    """Числа для таблицы 2. Скос после log1p считаем только по dem >= 0."""
    nonneg = values[values >= 0]
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "skew": float(pd.Series(values).skew()),
        "n_log": len(nonneg),
        "skew_log1p": float(pd.Series(np.log1p(nonneg)).skew()),
    }
def bootstrap_median(values, n_boot=2000, seed=42):
    """Эталон из методички: медленный, нужен для проверки на подвыборке."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype="float64")
    values = values[~np.isnan(values)]
    medians = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(values, size=len(values))
        medians[i] = np.median(sample)
    return np.percentile(medians, [2.5, 97.5])


def bootstrap_medians(values, n_boot=2000, seed=42):
    """Медианы n_boot бутстрап-выборок (метод счётчиков)."""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(values, return_counts=True)
    n = int(counts.sum())
    p = counts / n
    lo_pos, hi_pos = (n - 1) // 2, n // 2
    medians = np.empty(n_boot)
    for i in range(n_boot):
        cum = np.cumsum(rng.multinomial(n, p))
        a = uniq[np.searchsorted(cum, lo_pos, side="right")]
        b = uniq[np.searchsorted(cum, hi_pos, side="right")]
        medians[i] = (a + b) / 2
    return medians


def bootstrap_median_counts(values, n_boot=2000, seed=42):
    return np.percentile(bootstrap_medians(values, n_boot, seed), [2.5, 97.5])
def plot_hist_two_scales(values, stats, path):
    """Рисунок 7: гистограмма dem в исходном и логарифмическом масштабе."""
    nonneg = values[values >= 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.hist(values, bins=100, color="#4c78a8")
    ax.axvline(stats["median"], color="black", ls="--",
               label=f"медиана {stats['median']:.0f} м")
    ax.axvline(stats["mean"], color="#e45756", ls="--",
               label=f"среднее {stats['mean']:.0f} м")
    ax.set(title=f"Исходная шкала, асимметрия {stats['skew']:.2f}",
           xlabel="dem, м", ylabel="число записей")
    ax.legend()

    ax = axes[1]
    ax.hist(np.log1p(nonneg), bins=100, color="#4c78a8")
    ax.set(title=f"log1p(dem), только dem ≥ 0, асимметрия {stats['skew_log1p']:.2f}",
           xlabel="log1p(dem)", ylabel="число записей")

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig
def median_diff_ci(a, b, n_boot=2000, seed=42):
    """Разность медиан a - b и 95-процентный бутстрап-интервал."""
    diff = bootstrap_medians(a, n_boot, seed) - bootstrap_medians(b, n_boot, seed + 1)
    return float(np.median(a) - np.median(b)), np.percentile(diff, [2.5, 97.5])
def split_t_vs_rest(df, focus="T"):
    """Значения dem для класса focus и для остальных классов (без пропусков)."""
    d = df[[TARGET, GROUP_COL]].dropna()      # убирает и пропуск dem, и записи без класса
    y = d[TARGET].astype("float64")
    is_focus = d[GROUP_COL] == focus
    return y[is_focus].to_numpy(), y[~is_focus].to_numpy()


def test_hypothesis_1(df, focus="T"):
    a, b = split_t_vs_rest(df, focus)
    res = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    diff, ci = median_diff_ci(a, b)
    return {
        "n_focus": len(a), "n_rest": len(b),
        "median_focus": float(np.median(a)), "median_rest": float(np.median(b)),
        "diff": diff, "ci": ci,
        "p": float(res.pvalue),
        "cles": float(res.statistic / (len(a) * len(b))),
    }
def test_hypothesis_2(df, min_diff=50.0):
    """Краскела-Уоллиса по классам и попарные Манна-Уитни с поправкой Холма."""
    d = df[[TARGET, GROUP_COL]].dropna()
    y = d[TARGET].astype("float64")
    groups = {str(k): v.to_numpy()
              for k, v in y.groupby(d[GROUP_COL], observed=True)}

    kw = kruskal(*groups.values())

    pairs = list(combinations(groups, 2))
    raw = [mannwhitneyu(groups[a], groups[b], method="asymptotic").pvalue
           for a, b in pairs]
    reject, adjusted, _, _ = multipletests(raw, method="holm")

    medians = {k: float(np.median(v)) for k, v in groups.items()}
    table = pd.DataFrame({
        "a": [a for a, _ in pairs],
        "b": [b for _, b in pairs],
        "diff": [medians[a] - medians[b] for a, b in pairs],
        "p_holm": adjusted,
        "significant": reject,
    })
    table["important"] = table["diff"].abs() >= min_diff
    sizes = {k: len(v) for k, v in groups.items()}
    return kw, table, sizes, medians
def test_hypothesis_3(df, cutoff="2006-01-01"):
    """z-тест долей: доля записей с пропущенным dem до и после cutoff."""
    before = df[DATE_COL] < cutoff
    missing = df[TARGET].isna()

    counts = np.array([missing[before].sum(), missing[~before].sum()])
    nobs = np.array([before.sum(), (~before).sum()])
    stat, p = proportions_ztest(counts, nobs)

    shares = counts / nobs
    diff = shares[0] - shares[1]
    se = np.sqrt((shares * (1 - shares) / nobs).sum())
    return {
        "n_before": int(nobs[0]), "n_after": int(nobs[1]),
        "missing_before": int(counts[0]), "missing_after": int(counts[1]),
        "share_before": float(shares[0]), "share_after": float(shares[1]),
        "diff_pp": float(diff * 100),
        "ci_pp": (float((diff - 1.96 * se) * 100), float((diff + 1.96 * se) * 100)),
        "z": float(stat), "p": float(p),
    }
NUM_COLS = ["latitude", "longitude", "population", "elevation", TARGET]


def corr_matrices(df):
    """Матрицы Пирсона и Спирмена и их разность (Пирсон − Спирмен)."""
    num = df[NUM_COLS].astype("float64")
    pearson = num.corr(method="pearson")
    spearman = num.corr(method="spearman")
    return pearson, spearman, pearson - spearman
def plot_corr_gap(gap, path):
    """Рисунок 8: разность матриц корреляции Пирсона и Спирмена."""
    mask = np.triu(np.ones(gap.shape, dtype=bool))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(gap, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-0.4, vmax=0.4, ax=ax,
                cbar_kws={"label": "Пирсон − Спирмен"})
    ax.set_title("Разность корреляций: Пирсон − Спирмен")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig
def simpson_check(df, flag, group=GROUP_COL, target=TARGET):
    """Разность медиан цели (флаг истинен − ложен): во всём наборе и по группам."""
    d = pd.DataFrame({
        "y": df[target].astype("float64"),
        "flag": flag,
        "g": df[group],
    }).dropna(subset=["y", "g"])

    overall = d.groupby("flag")["y"].median()
    inside = d.groupby(["g", "flag"], observed=True)["y"].agg(["median", "size"]).unstack()
    med = inside["median"].reindex(columns=[False, True])
    n = inside["size"].reindex(columns=[False, True]).fillna(0).astype(int)

    table = pd.DataFrame({
        "n_true": n[True], "n_false": n[False],
        "median_true": med[True], "median_false": med[False],
    })
    table["diff"] = table["median_true"] - table["median_false"]
    return float(overall[True] - overall[False]), table
def plot_simpson(overall, table, path, min_n=100):
    """Рисунок 9: общая и групповые разности медиан на одном графике."""
    t = table[(table["n_true"] >= min_n) & (table["n_false"] >= min_n)].sort_values("diff")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(t.index.astype(str), t["diff"], color="#4c78a8")
    ax.axvline(overall, color="#e45756", ls="--", label=f"весь набор: {overall:+.0f} м")
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title="Разность медиан dem: население известно − неизвестно",
           xlabel="разность медиан, м", ylabel="класс объекта")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig