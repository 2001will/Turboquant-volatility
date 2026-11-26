"""
Step 1 - Download HOURLY candles from the public Binance data archive.

    python experiments/v2/download_hourly.py              # all 5 coins
    python experiments/v2/download_hourly.py --coin BTC-USD

Output: data/v2/<coin>_hourly.csv

Notes
- Months before a coin was listed (e.g. SOL before Aug 2020) return
  "not found"; that is expected and skipped.
- From 2025 Binance stores timestamps in MICROseconds instead of
  milliseconds. This script detects and handles both.
- Already-downloaded coins are skipped unless you pass --force.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile

import pandas as pd
import requests

from config_v2 import (
    COINS, DATA_V2, START_MONTH, END_MONTH, binance_symbol, coin_file,
)

BASE = "https://data.binance.vision/data/spot/monthly/klines"
COLUMNS = [
    "OpenTime", "Open", "High", "Low", "Close", "Volume", "CloseTime",
    "QuoteVolume", "Trades", "TakerBase", "TakerQuote", "Ignore",
]


def months_between(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def download_month(session, symbol: str, month: str) -> pd.DataFrame | None:
    url = f"{BASE}/{symbol}/1h/{symbol}-1h-{month}.zip"
    try:
        response = session.get(url, timeout=60)
        if response.status_code == 404:
            print(f"  {month}: not available (coin not listed yet?)")
            return None
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            name = [n for n in archive.namelist() if n.endswith(".csv")][0]
            with archive.open(name) as f:
                frame = pd.read_csv(f, header=None, names=COLUMNS)
        # Some files contain a header row; drop it if present.
        frame = frame[pd.to_numeric(frame["OpenTime"], errors="coerce").notna()]
        print(f"  {month}: {len(frame)} hours")
        return frame
    except Exception as error:  # network or file problem
        print(f"  {month}: FAILED ({error})")
        return None


def to_datetime_utc(open_time: pd.Series) -> pd.Series:
    values = pd.to_numeric(open_time).astype("int64")
    # Microsecond timestamps are ~1000x larger than millisecond ones.
    is_micro = values > 10**14
    millis = values.where(~is_micro, values // 1000)
    return pd.to_datetime(millis, unit="ms", utc=True)


def download_coin(coin: str, force: bool) -> None:
    symbol = binance_symbol(coin)
    out = DATA_V2 / f"{coin_file(coin)}_hourly.csv"
    if out.exists() and not force:
        print(f"{coin}: already downloaded ({out.name}), skipping")
        return

    print(f"\n{coin} ({symbol})")
    session = requests.Session()
    frames = [
        f for m in months_between(START_MONTH, END_MONTH)
        if (f := download_month(session, symbol, m)) is not None
    ]
    if not frames:
        sys.exit(f"No data downloaded for {coin}. Check your internet connection.")

    data = pd.concat(frames, ignore_index=True)
    data["Datetime"] = to_datetime_utc(data["OpenTime"])
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = (
        data[["Datetime", "Open", "High", "Low", "Close", "Volume"]]
        .dropna()
        .drop_duplicates("Datetime")
        .sort_values("Datetime")
        .reset_index(drop=True)
    )
    if (data[["Open", "High", "Low", "Close"]] <= 0).any().any():
        sys.exit(f"{coin}: non-positive prices found; aborting.")

    data.to_csv(out, index=False)
    print(f"{coin}: saved {len(data):,} hours "
          f"({data['Datetime'].iloc[0]} -> {data['Datetime'].iloc[-1]}) to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", choices=COINS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    DATA_V2.mkdir(parents=True, exist_ok=True)
    for coin in ([args.coin] if args.coin else COINS):
        download_coin(coin, args.force)


if __name__ == "__main__":
    main()
