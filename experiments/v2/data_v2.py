"""
Data loading, walk-forward splits, scaling, and the two classical
baselines (persistence and HAR). No PyTorch needed in this file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config_v2 import (
    DATA_V2, FEATURES, FOLDS, SEQUENCE_LENGTH, STRESS_QUANTILE, TARGET,
    VALIDATION_DAYS, coin_file,
)


def load_daily(coin: str) -> pd.DataFrame:
    path = DATA_V2 / f"{coin_file(coin)}_rv_daily.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run build_rv_dataset.py first")
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None)
    return df.sort_values("Date").reset_index(drop=True)


def fold_dates(fold: str):
    test_start, test_end = (pd.Timestamp(d) for d in FOLDS[fold])
    val_start = test_start - pd.Timedelta(days=VALIDATION_DAYS)
    return val_start, test_start, test_end


@dataclass
class Standardizer:
    """Mean/std scaling fitted on training data only."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        std = values.std(axis=0)
        return cls(values.mean(axis=0), np.where(std > 0, std, 1.0))

    def transform(self, values):
        return (values - self.mean) / self.std

    def inverse(self, values):
        return values * self.std + self.mean

    def to_dict(self):
        return {"mean": np.atleast_1d(self.mean).tolist(),
                "std": np.atleast_1d(self.std).tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["mean"]), np.array(d["std"]))


def make_fold_data(coin: str, fold: str) -> dict:
    """
    Build train / validation / test windows for one coin and fold.

    A window ending on day t (forecast origin) contains the features
    of days t-13..t and is labelled with log RV of day t+1.
    The split a window belongs to is decided by its origin date t.
    """
    df = load_daily(coin)
    val_start, test_start, test_end = fold_dates(fold)

    dates = df["Date"].to_numpy()
    is_train = df["Date"] < val_start
    if is_train.sum() < 200:
        raise ValueError(f"{coin} {fold}: only {is_train.sum()} training days")

    x_scaler = Standardizer.fit(df.loc[is_train, FEATURES].to_numpy())
    y_scaler = Standardizer.fit(df.loc[is_train, [TARGET]].to_numpy())

    X_all = x_scaler.transform(df[FEATURES].to_numpy()).astype(np.float32)
    y_all = y_scaler.transform(df[[TARGET]].to_numpy()).astype(np.float32)

    windows, labels, origins = [], [], []
    L = SEQUENCE_LENGTH
    for t in range(L - 1, len(df)):
        # Skip windows that straddle a missing calendar day.
        if (dates[t] - dates[t - L + 1]) != np.timedelta64(L - 1, "D"):
            continue
        windows.append(X_all[t - L + 1: t + 1])
        labels.append(y_all[t])
        origins.append(t)
    windows = np.stack(windows)
    labels = np.stack(labels)
    origins = np.array(origins)

    origin_dates = df["Date"].to_numpy()[origins]
    train = origin_dates < np.datetime64(val_start)
    val = (origin_dates >= np.datetime64(val_start)) & (origin_dates < np.datetime64(test_start))
    test = (origin_dates >= np.datetime64(test_start)) & (origin_dates <= np.datetime64(test_end))

    test_rows = origins[test]
    train_rv = df.loc[is_train, "RV"].to_numpy()

    return {
        "coin": coin,
        "fold": fold,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "X_train": windows[train], "y_train": labels[train],
        "X_val": windows[val], "y_val": labels[val],
        "X_test": windows[test], "y_test": labels[test],
        # Everything below is on the ORIGINAL (unscaled) RV scale.
        "test_origin_dates": df["Date"].to_numpy()[test_rows],
        "test_actual_rv": df["RV_next"].to_numpy()[test_rows],
        "test_today_rv": df["RV"].to_numpy()[test_rows],
        "stress_threshold": float(np.quantile(train_rv, STRESS_QUANTILE)),
        "df": df,
        "val_start": val_start,
        "test_start": test_start,
        "test_rows": test_rows,
    }


# ----------------------------------------------------------------- baselines
def persistence_forecast(fd: dict) -> np.ndarray:
    """Tomorrow's RV = today's RV."""
    return fd["test_today_rv"].copy()


def har_forecast(fd: dict) -> np.ndarray:
    """
    HAR-RV in logs (Corsi, 2009):
        log RV_{t+1} = b0 + b1 log RV_d + b2 log RV_w + b3 log RV_m
    Fitted by OLS on all data before the test period (train + validation),
    with a log-normal (smearing) bias correction when converting back.
    """
    df = fd["df"]
    fit = df[df["Date"] < fd["test_start"]]
    cols = ["log_RV_d", "log_RV_w", "log_RV_m"]

    X = np.column_stack([np.ones(len(fit)), fit[cols].to_numpy()])
    y = fit["log_RV_next"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    smear = float(np.mean(np.exp(y - X @ beta)))

    rows = df.loc[fd["test_rows"]]
    X_test = np.column_stack([np.ones(len(rows)), rows[cols].to_numpy()])
    return np.exp(X_test @ beta) * smear
