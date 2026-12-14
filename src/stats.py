"""Статистика лабораторной работы 3."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.config import ROOT

PLOTS_DIR = ROOT / "plots"
from src.eda import TARGET, load_clean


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


def bootstrap_median_counts(values, n_boot=2000, seed=42):
    """То же самое через счётчики: подходит, когда значений мало, а строк много.

    Число копий каждого значения в выборке с возвращением распределено
    мультиномиально, поэтому генерируем счётчики, а не сами строки.
    """
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(values, return_counts=True)
    n = int(counts.sum())
    p = counts / n
    lo_pos, hi_pos = (n - 1) // 2, n // 2      # позиции двух средних элементов
    medians = np.empty(n_boot)
    for i in range(n_boot):
        cum = np.cumsum(rng.multinomial(n, p))
        a = uniq[np.searchsorted(cum, lo_pos, side="right")]
        b = uniq[np.searchsorted(cum, hi_pos, side="right")]
        medians[i] = (a + b) / 2
    return np.percentile(medians, [2.5, 97.5])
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