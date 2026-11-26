"""
Step 2 - Turn hourly candles into a DAILY realized-volatility dataset.

    python experiments/v2/build_rv_dataset.py

Output: data/v2/<coin>_rv_daily.csv

Why this fixes the old problem
------------------------------
Old target: Volatility_7D.shift(-1) -> tomorrow's 7-day rolling std,
which shares 6 of its 7 returns with today's input feature.

New target: RV_{t+1} = sqrt( sum of squared HOURLY log returns
during day t+1 ). It uses only returns from day t+1, so no input
(which only uses day t and earlier) overlaps with it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config_v2 import COINS, DATA_V2, END_DATE, coin_file

MIN_HOURS = 20  # a day needs at least this many hourly returns


def build(coin: str) -> pd.DataFrame:
    hourly = pd.read_csv(DATA_V2 / f"{coin_file(coin)}_hourly.csv",
                         parse_dates=["Datetime"])
    hourly = hourly.sort_values("Datetime").reset_index(drop=True)

    # Hourly log return (first hour of each day uses the previous
    # day's last close, so overnight moves are included).
    hourly["r"] = np.log(hourly["Close"]).diff()
    # Ignore returns across gaps longer than one hour (exchange outages).
    gap = hourly["Datetime"].diff() != pd.Timedelta(hours=1)
    hourly.loc[gap, "r"] = np.nan
    hourly["Date"] = hourly["Datetime"].dt.floor("D")

    daily = hourly.groupby("Date").agg(
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
        SumSq=("r", lambda x: np.nansum(x.to_numpy() ** 2)),
        Hours=("r", "count"),
    )

    # Scale up days with a few missing hours; drop days with too few.
    daily = daily[daily["Hours"] >= MIN_HOURS].copy()
    daily["RV"] = np.sqrt(daily["SumSq"] * 24.0 / daily["Hours"])
    daily = daily[daily["RV"] > 0]

    # Require consecutive calendar days, so "t+1" really is tomorrow.
    daily = daily.asfreq("D")
    daily["Missing_Day"] = daily["RV"].isna()

    # ----- inputs: everything known at the end of day t -----------
    daily["log_RV_d"] = np.log(daily["RV"])
    daily["log_RV_w"] = np.log(daily["RV"].rolling(7).mean())
    daily["log_RV_m"] = np.log(daily["RV"].rolling(30).mean())
    daily["Log_Return"] = np.log(daily["Close"]).diff()
    daily["Volume_Log"] = np.log1p(daily["Volume"])
    daily["log_Range"] = np.log((daily["High"] - daily["Low"]) / daily["Close"])

    # ----- target: day t+1 only ------------------------------------
    daily["RV_next"] = daily["RV"].shift(-1)
    daily["log_RV_next"] = np.log(daily["RV_next"])

    daily = daily.loc[:END_DATE]
    daily = daily.replace([np.inf, -np.inf], np.nan)
    daily = daily.dropna(subset=[
        "log_RV_d", "log_RV_w", "log_RV_m", "Log_Return",
        "Volume_Log", "log_Range", "log_RV_next",
    ])

    out = daily.reset_index()[[
        "Date", "Open", "High", "Low", "Close", "Volume", "Hours", "RV",
        "log_RV_d", "log_RV_w", "log_RV_m", "Log_Return", "Volume_Log",
        "log_Range", "RV_next", "log_RV_next",
    ]]
    return out


def main() -> None:
    for coin in COINS:
        path = DATA_V2 / f"{coin_file(coin)}_hourly.csv"
        if not path.exists():
            print(f"{coin}: hourly file missing - run download_hourly.py first")
            continue
        daily = build(coin)
        daily.to_csv(DATA_V2 / f"{coin_file(coin)}_rv_daily.csv", index=False)

        # Leakage check: the target must not equal any lagged input.
        corr_same_day = np.corrcoef(daily["log_RV_d"], daily["log_RV_next"])[0, 1]
        print(f"{coin}: {len(daily):,} days "
              f"({daily['Date'].iloc[0].date()} -> {daily['Date'].iloc[-1].date()}), "
              f"corr(today RV, tomorrow RV) = {corr_same_day:.3f}")


if __name__ == "__main__":
    main()
