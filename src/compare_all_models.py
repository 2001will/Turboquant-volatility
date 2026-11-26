from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

ARIMA_PATH = RESULTS_DIR / "arima_results.csv"
LSTM_PATH = RESULTS_DIR / "lstm_results.csv"
TURBOQUANT_PATH = RESULTS_DIR / "turboquant_lstm_results.csv"

COMBINED_RESULTS_PATH = (
    RESULTS_DIR / "all_models_comparison.csv"
)

RMSE_FIGURE_PATH = (
    FIGURES_DIR / "all_models_rmse_comparison.png"
)

MAE_FIGURE_PATH = (
    FIGURES_DIR / "all_models_mae_comparison.png"
)

STORAGE_FIGURE_PATH = (
    FIGURES_DIR / "lstm_storage_comparison.png"
)

INFERENCE_FIGURE_PATH = (
    FIGURES_DIR / "lstm_inference_time_comparison.png"
)

COMPRESSION_FIGURE_PATH = (
    FIGURES_DIR / "turboquant_compression_summary.png"
)


def require_file(path: Path) -> None:
    """Stop with a clear message when an input file is missing."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required result file not found: {path}"
        )


def first_available(
    row: pd.Series,
    column_names: list[str],
    default: float = np.nan,
) -> float:
    """Return the first available numeric value."""

    for column_name in column_names:
        if column_name in row.index:
            value = row[column_name]

            if pd.notna(value):
                return float(value)

    return default


def load_arima_result() -> dict[str, object]:
    """Read the ARIMA result into a common format."""

    df = pd.read_csv(ARIMA_PATH)

    if df.empty:
        raise ValueError("ARIMA results file is empty.")

    row = df.iloc[0]

    return {
        "Model": "ARIMA",
        "Model_Type": "Classical statistical model",
        "Compression": "None",
        "Quantization_Bits": np.nan,
        "Rotation": "None",
        "Test_Size": first_available(
            row,
            ["Test_Size"],
        ),
        "RMSE": first_available(
            row,
            ["RMSE"],
        ),
        "MAE": first_available(
            row,
            ["MAE"],
        ),
        "MAPE_Percent": first_available(
            row,
            ["MAPE_Percent"],
        ),
        "R2": first_available(
            row,
            ["R2"],
        ),
        "Parameter_Storage_Bytes": np.nan,
        "Compression_Ratio": np.nan,
        "Storage_Reduction_Percent": np.nan,
        "Inference_Time_Seconds": np.nan,
    }


def load_lstm_result() -> dict[str, object]:
    """Read the original LSTM result into a common format."""

    df = pd.read_csv(LSTM_PATH)

    if df.empty:
        raise ValueError("LSTM results file is empty.")

    row = df.iloc[0]

    return {
        "Model": "Original LSTM",
        "Model_Type": "Neural forecasting model",
        "Compression": "None",
        "Quantization_Bits": 32,
        "Rotation": "None",
        "Test_Size": first_available(
            row,
            ["Test_Size"],
        ),
        "RMSE": first_available(
            row,
            ["RMSE"],
        ),
        "MAE": first_available(
            row,
            ["MAE"],
        ),
        "MAPE_Percent": first_available(
            row,
            ["MAPE_Percent"],
        ),
        "R2": first_available(
            row,
            ["R2"],
        ),
        "Parameter_Storage_Bytes": first_available(
            row,
            [
                "Model_Size_Bytes",
                "Parameter_Storage_Bytes",
            ],
        ),
        "Compression_Ratio": 1.0,
        "Storage_Reduction_Percent": 0.0,
        "Inference_Time_Seconds": first_available(
            row,
            ["Inference_Time_Seconds"],
        ),
    }


def load_turboquant_result() -> dict[str, object]:
    """
    Read only the compressed TurboQuant row.

    The TurboQuant results file normally also contains an original
    LSTM row, which we do not need because lstm_results.csv already
    supplies that baseline.
    """

    df = pd.read_csv(TURBOQUANT_PATH)

    if df.empty:
        raise ValueError(
            "TurboQuant results file is empty."
        )

    compressed_rows = df[
        df["Model"]
        .astype(str)
        .str.contains(
            "TurboQuant",
            case=False,
            na=False,
        )
    ]

    if compressed_rows.empty:
        raise ValueError(
            "Could not find the TurboQuant-compressed row."
        )

    row = compressed_rows.iloc[0]

    return {
        "Model": "TurboQuant-Inspired LSTM",
        "Model_Type": "Compressed neural model",
        "Compression": "3-bit quantization",
        "Quantization_Bits": first_available(
            row,
            ["Quantization_Bits"],
            default=3.0,
        ),
        "Rotation": (
            row["Rotation"]
            if "Rotation" in row.index
            else "FWHT"
        ),
        "Test_Size": np.nan,
        "RMSE": first_available(
            row,
            ["RMSE"],
        ),
        "MAE": first_available(
            row,
            ["MAE"],
        ),
        "MAPE_Percent": first_available(
            row,
            ["MAPE_Percent"],
        ),
        "R2": first_available(
            row,
            ["R2"],
        ),
        "Parameter_Storage_Bytes": first_available(
            row,
            [
                "Parameter_Storage_Bytes",
                "Model_Size_Bytes",
            ],
        ),
        "Compression_Ratio": first_available(
            row,
            ["Compression_Ratio"],
        ),
        "Storage_Reduction_Percent": first_available(
            row,
            ["Storage_Reduction_Percent"],
        ),
        "Inference_Time_Seconds": first_available(
            row,
            ["Inference_Time_Seconds"],
        ),
    }


def add_value_labels(
    axis: plt.Axes,
    decimal_places: int = 6,
) -> None:
    """Add numerical labels above bar-chart columns."""

    for bar in axis.patches:
        height = bar.get_height()

        if not np.isfinite(height):
            continue

        axis.annotate(
            f"{height:.{decimal_places}f}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                height,
            ),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def plot_accuracy_metric(
    comparison_df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Create an accuracy comparison chart."""

    plot_df = comparison_df[
        ["Model", metric]
    ].dropna()

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.bar(
        plot_df["Model"],
        plot_df[metric],
    )

    axis.set_title(title)
    axis.set_xlabel("Model")
    axis.set_ylabel(ylabel)
    axis.tick_params(
        axis="x",
        rotation=12,
    )

    add_value_labels(
        axis,
        decimal_places=6,
    )

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_lstm_storage(
    comparison_df: pd.DataFrame,
) -> None:
    """Compare storage only for the neural models."""

    neural_df = comparison_df[
        comparison_df["Model"].isin(
            [
                "Original LSTM",
                "TurboQuant-Inspired LSTM",
            ]
        )
    ][
        ["Model", "Parameter_Storage_Bytes"]
    ].dropna()

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    axis.bar(
        neural_df["Model"],
        neural_df["Parameter_Storage_Bytes"],
    )

    axis.set_title(
        "LSTM Parameter Storage Comparison"
    )
    axis.set_xlabel("Model")
    axis.set_ylabel("Estimated parameter storage (bytes)")
    axis.tick_params(
        axis="x",
        rotation=10,
    )

    add_value_labels(
        axis,
        decimal_places=0,
    )

    figure.tight_layout()
    figure.savefig(
        STORAGE_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_lstm_inference_time(
    comparison_df: pd.DataFrame,
) -> None:
    """Compare inference time for the neural models."""

    neural_df = comparison_df[
        comparison_df["Model"].isin(
            [
                "Original LSTM",
                "TurboQuant-Inspired LSTM",
            ]
        )
    ][
        ["Model", "Inference_Time_Seconds"]
    ].dropna()

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    axis.bar(
        neural_df["Model"],
        neural_df["Inference_Time_Seconds"],
    )

    axis.set_title(
        "LSTM Inference-Time Comparison"
    )
    axis.set_xlabel("Model")
    axis.set_ylabel("Median inference time (seconds)")
    axis.tick_params(
        axis="x",
        rotation=10,
    )

    add_value_labels(
        axis,
        decimal_places=8,
    )

    figure.tight_layout()
    figure.savefig(
        INFERENCE_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_compression_summary(
    comparison_df: pd.DataFrame,
) -> None:
    """Show TurboQuant storage reduction and compression ratio."""

    turboquant_row = comparison_df[
        comparison_df["Model"]
        == "TurboQuant-Inspired LSTM"
    ].iloc[0]

    labels = [
        "Compression ratio",
        "Storage reduction (%)",
    ]

    values = [
        turboquant_row["Compression_Ratio"],
        turboquant_row[
            "Storage_Reduction_Percent"
        ],
    ]

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    axis.bar(
        labels,
        values,
    )

    axis.set_title(
        "TurboQuant Compression Summary"
    )
    axis.set_ylabel("Reported value")

    add_value_labels(
        axis,
        decimal_places=2,
    )

    figure.tight_layout()
    figure.savefig(
        COMPRESSION_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    require_file(ARIMA_PATH)
    require_file(LSTM_PATH)
    require_file(TURBOQUANT_PATH)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_df = pd.DataFrame(
        [
            load_arima_result(),
            load_lstm_result(),
            load_turboquant_result(),
        ]
    )

    comparison_df.to_csv(
        COMBINED_RESULTS_PATH,
        index=False,
    )

    plot_accuracy_metric(
        comparison_df=comparison_df,
        metric="RMSE",
        title=(
            "Forecasting RMSE: ARIMA, LSTM, "
            "and TurboQuant-Inspired LSTM"
        ),
        ylabel="RMSE — lower is better",
        output_path=RMSE_FIGURE_PATH,
    )

    plot_accuracy_metric(
        comparison_df=comparison_df,
        metric="MAE",
        title=(
            "Forecasting MAE: ARIMA, LSTM, "
            "and TurboQuant-Inspired LSTM"
        ),
        ylabel="MAE — lower is better",
        output_path=MAE_FIGURE_PATH,
    )

    plot_lstm_storage(
        comparison_df
    )

    plot_lstm_inference_time(
        comparison_df
    )

    plot_compression_summary(
        comparison_df
    )

    display_columns = [
        "Model",
        "RMSE",
        "MAE",
        "MAPE_Percent",
        "R2",
        "Parameter_Storage_Bytes",
        "Compression_Ratio",
        "Storage_Reduction_Percent",
        "Inference_Time_Seconds",
    ]

    print("\nALL-MODEL COMPARISON")
    print("=" * 110)

    print(
        comparison_df[display_columns]
        .to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.8f}"
            ),
        )
    )

    best_rmse_row = comparison_df.loc[
        comparison_df["RMSE"].idxmin()
    ]

    print("\nSummary")
    print("-" * 50)
    print(
        "Lowest preliminary RMSE: "
        f"{best_rmse_row['Model']} "
        f"({best_rmse_row['RMSE']:.8f})"
    )

    print(
        "\nImportant: ARIMA currently uses a different "
        "test split from the LSTM models. Treat the "
        "three-model accuracy comparison as preliminary "
        "until all models use the same test dates."
    )

    print(
        f"\nCombined table: "
        f"{COMBINED_RESULTS_PATH}"
    )
    print(f"RMSE graph: {RMSE_FIGURE_PATH}")
    print(f"MAE graph: {MAE_FIGURE_PATH}")
    print(
        f"Storage graph: "
        f"{STORAGE_FIGURE_PATH}"
    )
    print(
        f"Inference graph: "
        f"{INFERENCE_FIGURE_PATH}"
    )
    print(
        f"Compression graph: "
        f"{COMPRESSION_FIGURE_PATH}"
    )


if __name__ == "__main__":
    main()
