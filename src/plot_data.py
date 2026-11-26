from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "btc_processed.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed data not found at {DATA_PATH}. "
            "Run preprocess.py first."
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"],
    )

    # Figure 1: Bitcoin closing price
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Close"])
    plt.title("Bitcoin Daily Closing Price")
    plt.xlabel("Date")
    plt.ylabel("BTC/USDT closing price")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "btc_closing_price.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Figure 2: Daily logarithmic returns
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Log_Return"])
    plt.title("Bitcoin Daily Logarithmic Returns")
    plt.xlabel("Date")
    plt.ylabel("Log return")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "btc_log_returns.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # Figure 3: Seven-day rolling volatility
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Volatility_7D"])
    plt.title("Bitcoin Seven-Day Rolling Volatility")
    plt.xlabel("Date")
    plt.ylabel("Volatility")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "btc_volatility_7d.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("Figures generated successfully:")
    print(FIGURES_DIR / "btc_closing_price.png")
    print(FIGURES_DIR / "btc_log_returns.png")
    print(FIGURES_DIR / "btc_volatility_7d.png")


if __name__ == "__main__":
    main()
