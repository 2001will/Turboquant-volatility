from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument(
    "--coin",
    required=True,
    choices=["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD"],
)
args = parser.parse_args()

symbol = args.coin.split("-")[0].lower()
RAW_DATA_PATH = PROJECT_ROOT / "data" / f"{symbol}usdt_daily.csv"
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / f"{symbol}_usd_processed.csv"
)

VOLATILITY_WINDOW = 7


def load_raw_data() -> pd.DataFrame:
    """Load and validate the raw Bitcoin dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_DATA_PATH}. "
            "Run download_data.py first."
        )

    df = pd.read_csv(
        RAW_DATA_PATH,
        parse_dates=["Date"],
    )

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = set(required_columns).difference(df.columns)

    if missing:
        raise ValueError(
            f"Raw dataset is missing columns: {sorted(missing)}"
        )

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create financial features for forecasting."""

    df = df.copy()
    df = df.sort_values("Date").reset_index(drop=True)

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Daily logarithmic return:
    # log(current closing price / previous closing price)
    df["Log_Return"] = np.log(
        df["Close"] / df["Close"].shift(1)
    )

    # Seven-day historical volatility:
    # rolling standard deviation of daily log returns.
    df["Volatility_7D"] = (
        df["Log_Return"]
        .rolling(window=VOLATILITY_WINDOW)
        .std()
    )

    # Additional model inputs.
    df["Volume_Log"] = np.log1p(df["Volume"])

    df["Price_Range"] = (
        df["High"] - df["Low"]
    ) / df["Close"]

    df["Close_Change"] = df["Close"].pct_change()

    # Forecast target:
    # today's predictors estimate tomorrow's volatility.
    df["Target_Next_Volatility"] = (
        df["Volatility_7D"].shift(-1)
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.dropna().reset_index(drop=True)

    return df


def validate_processed_data(df: pd.DataFrame) -> None:
    """Check the forecasting dataset before saving."""

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Log_Return",
        "Volatility_7D",
        "Volume_Log",
        "Price_Range",
        "Close_Change",
        "Target_Next_Volatility",
    ]

    missing = set(required_columns).difference(df.columns)

    if missing:
        raise ValueError(
            f"Processed dataset is missing columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Processed dataset is empty.")

    if len(df) < 300:
        raise ValueError(
            f"Processed dataset contains only {len(df)} rows."
        )

    if df.isna().any().any():
        raise ValueError(
            "Processed dataset still contains missing values."
        )

    if not df["Date"].is_monotonic_increasing:
        raise ValueError(
            "Processed dataset is not sorted by date."
        )

    if df["Volatility_7D"].lt(0).any():
        raise ValueError(
            "Volatility contains negative values."
        )

    if df["Target_Next_Volatility"].lt(0).any():
        raise ValueError(
            "Target volatility contains negative values."
        )


def main() -> None:
    raw_df = load_raw_data()
    processed_df = engineer_features(raw_df)
    validate_processed_data(processed_df)

    processed_df.to_csv(
        PROCESSED_DATA_PATH,
        index=False,
    )

    print("Preprocessing completed successfully.")
    print("=" * 45)
    print(f"Raw rows: {len(raw_df)}")
    print(f"Processed rows: {len(processed_df)}")
    print(f"Columns: {len(processed_df.columns)}")
    print(f"First date: {processed_df['Date'].min()}")
    print(f"Last date: {processed_df['Date'].max()}")
    print(f"Saved to: {PROCESSED_DATA_PATH}")

    display_columns = [
        "Date",
        "Close",
        "Log_Return",
        "Volatility_7D",
        "Target_Next_Volatility",
    ]

    print("\nFirst five processed rows:")
    print(
        processed_df[display_columns]
        .head()
        .to_string(index=False)
    )

    print("\nFeature summary:")
    print(
        processed_df[
            [
                "Log_Return",
                "Volatility_7D",
                "Volume_Log",
                "Price_Range",
                "Close_Change",
                "Target_Next_Volatility",
            ]
        ]
        .describe()
        .round(6)
    )


if __name__ == "__main__":
    main()
