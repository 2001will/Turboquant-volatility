"""
Forecast-evaluation metrics and statistical tests. No PyTorch needed.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(actual, forecast) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def mae(actual, forecast) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def qlike_series(actual_vol, forecast_vol) -> np.ndarray:
    """
    QLIKE loss on VARIANCES (Patton, 2011), the standard robust loss
    for volatility forecasts:  s/h - log(s/h) - 1,  s = RV^2, h = forecast^2.
    Zero for a perfect forecast; penalises under-prediction more.
    """
    forecast_vol = np.maximum(forecast_vol, 1e-8)
    ratio = (actual_vol ** 2) / (forecast_vol ** 2)
    return ratio - np.log(ratio) - 1.0


def qlike(actual_vol, forecast_vol) -> float:
    return float(np.mean(qlike_series(actual_vol, forecast_vol)))


def all_metrics(actual, forecast) -> dict:
    return {"RMSE": rmse(actual, forecast),
            "MAE": mae(actual, forecast),
            "QLIKE": qlike(actual, forecast)}


def diebold_mariano(loss_a, loss_b, horizon: int = 1) -> tuple[float, float]:
    """
    Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample
    correction. Negative statistic -> model A has LOWER loss than B.
    Returns (statistic, two-sided p-value).
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    d_mean = d.mean()
    # Long-run variance with (horizon - 1) autocovariance lags
    gamma0 = np.mean((d - d_mean) ** 2)
    lrv = gamma0 + 2 * sum(
        np.mean((d[k:] - d_mean) * (d[:-k] - d_mean)) for k in range(1, horizon)
    )
    if lrv <= 0:
        return 0.0, 1.0
    dm = d_mean / np.sqrt(lrv / n)
    correction = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = dm * correction
    p_value = 2 * stats.t.sf(abs(statistic), df=n - 1)
    return float(statistic), float(p_value)


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def paired_comparison(direct, other) -> dict:
    """
    Compare two methods on matched units (e.g. seed-averaged
    coin-fold results). Positive improvement = 'other' is better.
    """
    direct = np.asarray(direct)
    other = np.asarray(other)
    diff = direct - other
    improvement = 100 * (direct.mean() - other.mean()) / direct.mean()
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    wilcoxon_p = (stats.wilcoxon(direct, other).pvalue
                  if np.any(diff != 0) else 1.0)
    sign_p = (stats.binomtest(wins, wins + losses).pvalue
              if wins + losses > 0 else 1.0)
    dz = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0
    return {"N_Units": len(diff), "Improvement_Percent": improvement,
            "Wins": wins, "Losses": losses, "Wilcoxon_p": float(wilcoxon_p),
            "Sign_p": float(sign_p), "Cohens_dz": float(dz)}
