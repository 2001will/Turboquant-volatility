from __future__ import annotations

import argparse
import io
import sys
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
parser = argparse.ArgumentParser()
parser.add_argument(
    "--coin",
    required=True,
    choices=["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD"],
)
args = parser.parse_args()

SYMBOL = args.coin.split("-")[0] + "USDT"
OUTPUT_PATH = DATA_DIR / f"{SYMBOL.lower()}_daily.csv"

INTERVAL = "1d"

# Research period for the initial experiment.
START_YEAR = 2023
START_MONTH = 1
END_YEAR = 2024
END_MONTH = 12

BINANCE_BASE_URL = (
    "https://data.binance.vision/data/spot/monthly/"
    f"klines/{SYMBOL}/{INTERVAL}"
)

COLUMN_NAMES = [
    "OpenTime",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "CloseTime",
    "QuoteAssetVolume",
    "NumberTrades",
    "TakerBuyBaseVolume",
    "TakerBuyQuoteVolume",
    "Ignore",
]


def generate_months(
    start_year: int,
    start_month: int,
    end_year: int,
    end_month: int,
) -> list[str]:
    """Return month labels such as 2023-01 and 2023-02."""

    months: list[str] = []

    current_year = start_year
    current_month = start_month

    while (current_year, current_month) <= (end_year, end_month):
        months.append(f"{current_year:04d}-{current_month:02d}")

        current_month += 1

        if current_month == 13:
            current_month = 1
            current_year += 1

    return months


def download_month(
    session: requests.Session,
    month: str,
) -> pd.DataFrame | None:
    """Download and read one monthly Binance ZIP archive."""

    file_name = f"{SYMBOL}-{INTERVAL}-{month}.zip"
    url = f"{BINANCE_BASE_URL}/{file_name}"

    print(f"Downloading {month}...")

    try:
        response = session.get(url, timeout=60)
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            csv_files = [
                name
                for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_files:
                raise ValueError("ZIP archive contains no CSV file.")

            with archive.open(csv_files[0]) as csv_file:
                frame = pd.read_csv(
                    csv_file,
                    header=None,
                    names=COLUMN_NAMES,
                )

        print(f"  Success: {len(frame)} rows")
        return frame

    except requests.RequestException as error:
        print(f"  Network failure: {error}")
    except zipfile.BadZipFile:
        print("  Failure: downloaded file was not a valid ZIP archive.")
    except (ValueError, pd.errors.ParserError) as error:
        print(f"  Data failure: {error}")

    return None


def clean_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean timestamps, numeric columns, duplicates, and ordering."""

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "QuoteAssetVolume",
        "NumberTrades",
        "TakerBuyBaseVolume",
        "TakerBuyQuoteVolume",
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame["Date"] = pd.to_datetime(
        frame["OpenTime"],
        unit="ms",
        errors="coerce",
        utc=True,
    )

    frame = frame[
        ["Date", "Open", "High", "Low", "Close", "Volume"]
    ].copy()

    frame = frame.dropna()
    frame = frame.drop_duplicates(subset=["Date"])
    frame = frame.sort_values("Date").reset_index(drop=True)

    return frame


def validate_data(frame: pd.DataFrame) -> None:
    """Raise an error when the downloaded dataset is unsuitable."""

    required_columns = {
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    }

    missing_columns = required_columns.difference(frame.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if frame.empty:
        raise ValueError("Downloaded dataset is empty.")

    if len(frame) < 365:
        raise ValueError(
            f"Only {len(frame)} rows were downloaded. "
            "At least 365 daily observations are required."
        )

    if frame["Date"].duplicated().any():
        raise ValueError("Duplicate dates remain in the dataset.")

    if frame[["Open", "High", "Low", "Close"]].le(0).any().any():
        raise ValueError("Price columns contain zero or negative values.")

    if frame["Volume"].lt(0).any():
        raise ValueError("Volume contains negative values.")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    months = generate_months(
        START_YEAR,
        START_MONTH,
        END_YEAR,
        END_MONTH,
    )

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "TurboQuant-Research/1.0 "
                "(academic time-series experiment)"
            )
        }
    )

    monthly_frames: list[pd.DataFrame] = []

    for month in months:
        frame = download_month(session, month)

        if frame is not None:
            monthly_frames.append(frame)

    if not monthly_frames:
        print("No monthly files were downloaded successfully.")
        sys.exit(1)

    combined = pd.concat(monthly_frames, ignore_index=True)
    cleaned = clean_data(combined)

    try:
        validate_data(cleaned)
    except ValueError as error:
        print(f"Validation failed: {error}")
        sys.exit(1)

    cleaned.to_csv(OUTPUT_PATH, index=False)

    print("\nDataset completed successfully.")
    print(f"Rows: {len(cleaned)}")
    print(f"Columns: {len(cleaned.columns)}")
    print(f"First date: {cleaned['Date'].min()}")
    print(f"Last date: {cleaned['Date'].max()}")
    print(f"Saved to: {OUTPUT_PATH}")
    print("\nFirst five rows:")
    print(cleaned.head())


if __name__ == "__main__":
    main()
