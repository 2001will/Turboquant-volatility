from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from statsmodels.tsa.arima.model import ARIMA


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "btc_processed.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

RESULTS_PATH = RESULTS_DIR / "arima_results.csv"
PREDICTIONS_PATH = RESULTS_DIR / "arima_predictions.csv"
METADATA_PATH = RESULTS_DIR / "arima_metadata.json"
FIGURE_PATH = FIGURES_DIR / "arima_forecast.png"

TRAIN_RATIO = 0.70
ARIMA_ORDER = (2, 0, 2)


def load_data() -> pd.DataFrame:
    """Load the processed time-series dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {DATA_PATH}. "
            "Run preprocess.py first."
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"],
    )

    required_columns = [
        "Date",
        "Volatility_7D",
        "Target_Next_Volatility",
    ]

    missing = set(required_columns).difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df.sort_values("Date").reset_index(drop=True)

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    return df


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate forecasting performance metrics."""

    rmse = float(
        np.sqrt(
            mean_squared_error(actual, predicted)
        )
    )

    mae = float(
        mean_absolute_error(actual, predicted)
    )

    r2 = float(
        r2_score(actual, predicted)
    )

    epsilon = 1e-8

    mape = float(
        np.mean(
            np.abs(
                (actual - predicted)
                / np.maximum(np.abs(actual), epsilon)
            )
        )
        * 100
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE_Percent": mape,
        "R2": r2,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    # ARIMA receives the historical volatility series.
    series = df["Volatility_7D"].astype(float)

    train_size = int(len(series) * TRAIN_RATIO)

    if train_size <= 10:
        raise ValueError("Training dataset is too small.")

    train = series.iloc[:train_size]
    test = series.iloc[train_size:]

    test_dates = df["Date"].iloc[train_size:].reset_index(drop=True)

    print("ARIMA benchmark experiment")
    print("=" * 45)
    print(f"Total observations: {len(series)}")
    print(f"Training observations: {len(train)}")
    print(f"Testing observations: {len(test)}")
    print(f"ARIMA order: {ARIMA_ORDER}")
    print("\nFitting ARIMA model...")

    # Financial series may produce convergence warnings.
    # They are displayed but do not automatically mean the run failed.
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")

        model = ARIMA(
            train,
            order=ARIMA_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        fitted_model = model.fit()

        forecast = fitted_model.forecast(
            steps=len(test)
        )

    predictions = np.asarray(
        forecast,
        dtype=np.float64,
    )

    actual = test.to_numpy(dtype=np.float64)

    if len(predictions) != len(actual):
        raise ValueError(
            "Prediction length does not match test length."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "ARIMA generated invalid predictions."
        )

    metrics = calculate_metrics(
        actual=actual,
        predicted=predictions,
    )

    results_df = pd.DataFrame(
        [
            {
                "Model": "ARIMA",
                "Order": str(ARIMA_ORDER),
                "Train_Ratio": TRAIN_RATIO,
                "Train_Size": len(train),
                "Test_Size": len(test),
                **metrics,
            }
        ]
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    predictions_df = pd.DataFrame(
        {
            "Date": test_dates,
            "Actual_Volatility": actual,
            "Predicted_Volatility": predictions,
            "Residual": actual - predictions,
        }
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metadata = {
        "model": "ARIMA",
        "order": list(ARIMA_ORDER),
        "train_ratio": TRAIN_RATIO,
        "train_size": len(train),
        "test_size": len(test),
        "data_path": str(DATA_PATH),
        "warnings": [
            str(item.message)
            for item in captured_warnings
        ],
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    plt.figure(figsize=(12, 6))

    plt.plot(
        test_dates,
        actual,
        label="Actual volatility",
    )

    plt.plot(
        test_dates,
        predictions,
        label="ARIMA forecast",
    )

    plt.title(
        "ARIMA Forecast vs Actual Bitcoin Volatility"
    )
    plt.xlabel("Date")
    plt.ylabel("Seven-day volatility")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nARIMA experiment completed successfully.")
    print("-" * 45)

    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.8f}")

    print(f"\nResults saved to: {RESULTS_PATH}")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")
    print(f"Figure saved to: {FIGURE_PATH}")

    if captured_warnings:
        print(
            f"\nThe model generated "
            f"{len(captured_warnings)} warning(s)."
        )
        print(
            "These were saved in arima_metadata.json "
            "for research transparency."
        )


if __name__ == "__main__":
    main()
