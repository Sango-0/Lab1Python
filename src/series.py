"""Временной ряд лабораторной работы 3."""
from src.eda import load_clean, monthly_series, DATE_COL, TARGET
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
from src.config import ROOT
from statsmodels.graphics.tsaplots import plot_acf
PLOTS_DIR = ROOT / "plots"

def load_monthly():
    """Месячный ряд из лабораторной 2: records, median, mean."""
    df = load_clean(columns=[DATE_COL, TARGET])
    return monthly_series(df)


def series_info(monthly):
    """Параметры ряда для таблицы 4."""
    s = monthly["records"]
    return {
        "n_periods": len(s),
        "n_empty": int((s == 0).sum()),
        "first": s.index.min(),
        "last": s.index.max(),
        "max_records": int(s.max()),
        "max_month": s.idxmax(),
    }
def smooth_series(s, window=12, alpha=0.3):
    """Исходный ряд, скользящее среднее и медиана, экспоненциальное сглаживание."""
    return pd.DataFrame({
        "series": s,
        "rolling_mean": s.rolling(window, center=True).mean(),
        "rolling_median": s.rolling(window, center=True).median(),
        "ewm": s.ewm(alpha=alpha).mean(),
    })


def plot_smooth(smooth, path, window=12, alpha=0.3):
    """Рисунок 10: ряд и два способа сглаживания (ось Y логарифмическая)."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(smooth.index, smooth["series"], color="#9ecae1", lw=1, label="ряд")
    ax.plot(smooth.index, smooth["rolling_mean"], color="#e45756",
            label=f"скользящее среднее, окно {window}")
    ax.plot(smooth.index, smooth["ewm"], color="#54a24b",
            label=f"экспоненциальное, alpha = {alpha}")
    ax.set_yscale("log")
    ax.set(title="Число записей по месяцам последней правки",
           xlabel="месяц", ylabel="записей в месяц (лог. шкала)")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig
def decompose(s, period=12):
    """Мультипликативная декомпозиция: ряд = тренд × сезонность × остаток."""
    if len(s) < 2 * period:
        raise ValueError("ряд короче двух периодов сезонности")
    return seasonal_decompose(s, model="multiplicative", period=period)


def plot_decompose(parts, path):
    """Рисунок 11: ряд, тренд, сезонность, остаток."""
    pieces = [("ряд", parts.observed), ("тренд", parts.trend),
              ("сезонность", parts.seasonal), ("остаток", parts.resid)]
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for ax, (name, data) in zip(axes, pieces):
        ax.plot(data.index, data, lw=1)
        ax.set_ylabel(name)
    for ax in (axes[0], axes[1], axes[3]):
        ax.set_yscale("log")
    axes[2].axhline(1, color="black", lw=0.8)
    axes[3].axhline(1, color="black", lw=0.8)
    axes[0].set_title("Декомпозиция ряда (мультипликативная, период 12)")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig
def resid_outliers(parts, k=3.0):
    """Месяцы, где лог-остаток дальше k робастных σ от медианы."""
    r = np.log(parts.resid.dropna())
    spread = 1.4826 * (r - r.median()).abs().median()
    mask = (r - r.median()).abs() > k * spread
    out = pd.DataFrame({"residual": np.exp(r[mask])})
    return out, float(spread)


def breakpoints(s, w=12, top=3, gap=12):
    """Кандидаты в точки перелома: наибольшая разность уровней до и после."""
    ls = np.log(s)
    rows = []
    for i in range(w, len(s) - w + 1):
        before = ls.iloc[i - w:i].mean()
        after = ls.iloc[i:i + w].mean()
        rows.append((s.index[i], np.exp(before), np.exp(after), after - before))
    t = pd.DataFrame(rows, columns=["month", "level_before", "level_after",
                                    "log_jump"]).set_index("month")
    picked = []
    for month in t["log_jump"].abs().sort_values(ascending=False).index:
        if all(abs((month.year - m.year) * 12 + month.month - m.month) >= gap
               for m in picked):
            picked.append(month)
        if len(picked) == top:
            break
    out = t.loc[picked].copy()
    out["ratio"] = out["level_after"] / out["level_before"]
    return out
def detrended(s):
    """Ряд без тренда: разности логарифмов соседних месяцев."""
    return np.log(s).diff().dropna()


def acf_values(s, max_lag=24):
    d = detrended(s)
    return pd.Series({k: d.autocorr(lag=k) for k in range(1, max_lag + 1)})


def plot_acf_detrended(s, path, max_lag=24):
    """Рисунок 12: автокорреляция ряда без тренда."""
    fig, ax = plt.subplots(figsize=(9, 4))
    plot_acf(detrended(s), lags=max_lag, ax=ax)
    ax.set(title="Автокорреляция разностей логарифмов ряда",
           xlabel="лаг, месяцев", ylabel="автокорреляция")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    return fig