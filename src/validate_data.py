from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "btc_usdt_daily.csv"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Run download_data.py first."
        )

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])

    print("Dataset validation report")
    print("=" * 40)
    print(f"File: {DATA_PATH}")
    print(f"Shape: {df.shape}")
    print(f"First date: {df['Date'].min()}")
    print(f"Last date: {df['Date'].max()}")
    print(f"Duplicate dates: {df['Date'].duplicated().sum()}")
    print("\nMissing values:")
    print(df.isna().sum())

    print("\nNumeric summary:")
    print(
        df[["Open", "High", "Low", "Close", "Volume"]]
        .describe()
        .round(4)
    )

    expected_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    if list(df.columns) != expected_columns:
        raise ValueError(
            f"Unexpected columns: {list(df.columns)}"
        )

    if len(df) < 365:
        raise ValueError("Dataset is too small for this experiment.")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if df["Date"].duplicated().any():
        raise ValueError("Dataset contains duplicate dates.")

    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Dates are not sorted chronologically.")

    invalid_ohlc = (
        (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
    )

    if invalid_ohlc.any():
        raise ValueError(
            f"Found {int(invalid_ohlc.sum())} invalid OHLC rows."
        )

    print("\nValidation passed successfully.")


if __name__ == "__main__":
    main()
