from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from lstm_baseline import (
    FEATURE_COLUMNS,
    HIDDEN_SIZE,
    NUM_LAYERS,
    DROPOUT,
    SEQUENCE_LENGTH,
    TARGET_COLUMN,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    VolatilityLSTM,
    create_sequences,
)

from turboquant_cpu import (
    BLOCK_SIZE,
    compress_state_dict,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "btc_processed.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "lstm_baseline.pth"
SCALER_PATH = PROJECT_ROOT / "models" / "lstm_scaler.pkl"

COMPRESSED_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "turboquant_lstm_reconstructed.pth"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_lstm_results.csv"
)

TENSOR_STATS_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_tensor_stats.csv"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_lstm_predictions.csv"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_lstm_metadata.json"
)

FORECAST_PATH = (
    PROJECT_ROOT
    / "figures"
    / "turboquant_lstm_forecast.png"
)

COMPARISON_PATH = (
    PROJECT_ROOT
    / "figures"
    / "lstm_turboquant_rmse_comparison.png"
)


def select_device() -> torch.device:
    """Use Apple MPS when available, otherwise CPU."""

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate forecasting metrics."""

    actual_flat = actual.reshape(-1)
    predicted_flat = predicted.reshape(-1)

    rmse = float(
        np.sqrt(
            mean_squared_error(
                actual_flat,
                predicted_flat,
            )
        )
    )

    mae = float(
        mean_absolute_error(
            actual_flat,
            predicted_flat,
        )
    )

    r2 = float(
        r2_score(
            actual_flat,
            predicted_flat,
        )
    )

    epsilon = 1e-8

    mape = float(
        np.mean(
            np.abs(
                (actual_flat - predicted_flat)
                / np.maximum(
                    np.abs(actual_flat),
                    epsilon,
                )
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


def load_test_data() -> tuple[
    torch.Tensor,
    np.ndarray,
    np.ndarray,
]:
    """Reconstruct the exact chronological LSTM test set."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler not found: {SCALER_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"],
    )

    df = df.sort_values("Date").reset_index(drop=True)

    with SCALER_PATH.open("rb") as file:
        scaler_bundle = pickle.load(file)

    feature_scaler = scaler_bundle["feature_scaler"]
    target_scaler = scaler_bundle["target_scaler"]

    raw_features = df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float64)

    raw_targets = df[
        [TARGET_COLUMN]
    ].to_numpy(dtype=np.float64)

    dates = df["Date"].to_numpy()

    scaled_features = feature_scaler.transform(
        raw_features
    )

    scaled_targets = target_scaler.transform(
        raw_targets
    )

    X, y, sequence_dates = create_sequences(
        scaled_features,
        scaled_targets,
        dates,
        SEQUENCE_LENGTH,
    )

    validation_end = int(
        len(df)
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    sequence_validation_end = (
        validation_end - SEQUENCE_LENGTH
    )

    X_test = X[sequence_validation_end:]
    y_test = y[sequence_validation_end:]
    test_dates = sequence_dates[sequence_validation_end:]

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
    )

    actual_unscaled = target_scaler.inverse_transform(
        y_test
    )

    return (
        X_test_tensor,
        actual_unscaled,
        test_dates,
    )


def create_model() -> VolatilityLSTM:
    """Create the same architecture used during training."""

    return VolatilityLSTM(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )


def predict_model(
    model: torch.nn.Module,
    X_test: torch.Tensor,
    target_scaler,
    device: torch.device,
    repetitions: int = 30,
) -> tuple[np.ndarray, float]:
    """
    Run predictions and calculate median inference latency.

    Repeated runs provide a more stable timing measurement than one run.
    """

    model = model.to(device)
    model.eval()

    device_input = X_test.to(device)

    timings: list[float] = []
    final_prediction: torch.Tensor | None = None

    with torch.no_grad():
        # Warm-up runs.
        for _ in range(5):
            _ = model(device_input)

        if device.type == "mps":
            torch.mps.synchronize()

        for _ in range(repetitions):
            start = time.perf_counter()

            prediction = model(device_input)

            if device.type == "mps":
                torch.mps.synchronize()

            timings.append(
                time.perf_counter() - start
            )

            final_prediction = prediction

    if final_prediction is None:
        raise RuntimeError("Prediction was not produced.")

    prediction_scaled = (
        final_prediction
        .detach()
        .cpu()
        .numpy()
    )

    prediction_unscaled = (
        target_scaler.inverse_transform(
            prediction_scaled
        )
    )

    median_inference_seconds = float(
        np.median(timings)
    )

    return (
        prediction_unscaled,
        median_inference_seconds,
    )


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained LSTM model not found: {MODEL_PATH}"
        )

    device = select_device()

    print("TurboQuant-inspired LSTM experiment")
    print("=" * 52)
    print(f"Device: {device}")
    print(f"Quantization bits: 3")
    print(f"Rotation block size: {BLOCK_SIZE}")

    X_test, actual_values, test_dates = load_test_data()

    with SCALER_PATH.open("rb") as file:
        scaler_bundle = pickle.load(file)

    target_scaler = scaler_bundle["target_scaler"]

    original_state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    original_model = create_model()
    original_model.load_state_dict(original_state)

    (
        reconstructed_state,
        tensor_stats,
    ) = compress_state_dict(
        state_dict=original_state,
        block_size=BLOCK_SIZE,
        compress_biases=False,
    )

    compressed_model = create_model()
    compressed_model.load_state_dict(
        reconstructed_state
    )

    torch.save(
        reconstructed_state,
        COMPRESSED_MODEL_PATH,
    )

    original_predictions, original_latency = (
        predict_model(
            model=original_model,
            X_test=X_test,
            target_scaler=target_scaler,
            device=device,
        )
    )

    compressed_predictions, compressed_latency = (
        predict_model(
            model=compressed_model,
            X_test=X_test,
            target_scaler=target_scaler,
            device=device,
        )
    )

    original_metrics = calculate_metrics(
        actual=actual_values,
        predicted=original_predictions,
    )

    compressed_metrics = calculate_metrics(
        actual=actual_values,
        predicted=compressed_predictions,
    )

    tensor_stats_df = pd.DataFrame(
        [
            {
                "Tensor": stat.tensor_name,
                "Values": stat.number_of_values,
                "Original_Bytes": stat.original_bytes,
                "Packed_Index_Bytes": stat.packed_index_bytes,
                "Scale_Bytes": stat.scale_bytes,
                "Metadata_Bytes": stat.metadata_bytes,
                "Estimated_Compressed_Bytes": (
                    stat.estimated_compressed_bytes
                ),
                "Reconstruction_MSE": (
                    stat.reconstruction_mse
                ),
            }
            for stat in tensor_stats
        ]
    )

    tensor_stats_df.to_csv(
        TENSOR_STATS_PATH,
        index=False,
    )

    original_parameter_bytes = int(
        tensor_stats_df["Original_Bytes"].sum()
    )

    estimated_compressed_bytes = int(
        tensor_stats_df[
            "Estimated_Compressed_Bytes"
        ].sum()
    )

    compression_ratio = (
        original_parameter_bytes
        / estimated_compressed_bytes
    )

    storage_reduction_percent = (
        1
        - (
            estimated_compressed_bytes
            / original_parameter_bytes
        )
    ) * 100

    reconstructed_file_bytes = (
        COMPRESSED_MODEL_PATH.stat().st_size
    )

    results_df = pd.DataFrame(
        [
            {
                "Model": "Original LSTM",
                "Quantization_Bits": 32,
                "Rotation": "None",
                "Parameter_Storage_Bytes": (
                    original_parameter_bytes
                ),
                "Compression_Ratio": 1.0,
                "Storage_Reduction_Percent": 0.0,
                "Inference_Time_Seconds": (
                    original_latency
                ),
                **original_metrics,
            },
            {
                "Model": "TurboQuant-Inspired LSTM",
                "Quantization_Bits": 3,
                "Rotation": "FWHT",
                "Parameter_Storage_Bytes": (
                    estimated_compressed_bytes
                ),
                "Compression_Ratio": (
                    compression_ratio
                ),
                "Storage_Reduction_Percent": (
                    storage_reduction_percent
                ),
                "Inference_Time_Seconds": (
                    compressed_latency
                ),
                **compressed_metrics,
            },
        ]
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    predictions_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(test_dates),
            "Actual_Volatility": (
                actual_values.reshape(-1)
            ),
            "Original_LSTM_Prediction": (
                original_predictions.reshape(-1)
            ),
            "TurboQuant_LSTM_Prediction": (
                compressed_predictions.reshape(-1)
            ),
        }
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metadata = {
        "implementation": (
            "CPU/Mac-compatible TurboQuant-inspired prototype"
        ),
        "official_cuda_implementation": False,
        "quantization_bits": 3,
        "rotation": "orthonormal FWHT",
        "block_size": BLOCK_SIZE,
        "biases_compressed": False,
        "original_parameter_bytes": (
            original_parameter_bytes
        ),
        "estimated_packed_parameter_bytes": (
            estimated_compressed_bytes
        ),
        "compression_ratio": compression_ratio,
        "storage_reduction_percent": (
            storage_reduction_percent
        ),
        "reconstructed_float_state_file_bytes": (
            reconstructed_file_bytes
        ),
        "storage_note": (
            "The reconstructed .pth file contains float32 weights "
            "for PyTorch inference. The estimated compressed storage "
            "represents packed 3-bit codes, scales, and metadata."
        ),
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
        predictions_df["Date"],
        predictions_df["Actual_Volatility"],
        label="Actual volatility",
    )
    plt.plot(
        predictions_df["Date"],
        predictions_df[
            "Original_LSTM_Prediction"
        ],
        label="Original LSTM",
    )
    plt.plot(
        predictions_df["Date"],
        predictions_df[
            "TurboQuant_LSTM_Prediction"
        ],
        label="TurboQuant-inspired LSTM",
    )
    plt.title(
        "Original and TurboQuant-Inspired LSTM Forecasts"
    )
    plt.xlabel("Date")
    plt.ylabel("Next-day seven-day volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FORECAST_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(
        results_df["Model"],
        results_df["RMSE"],
    )
    plt.title("Forecasting RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(
        COMPARISON_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("\nExperiment completed successfully.")
    print("-" * 52)
    print(
        f"Original LSTM RMSE: "
        f"{original_metrics['RMSE']:.8f}"
    )
    print(
        f"TurboQuant LSTM RMSE: "
        f"{compressed_metrics['RMSE']:.8f}"
    )
    print(
        f"Original parameter storage: "
        f"{original_parameter_bytes} bytes"
    )
    print(
        f"Estimated packed storage: "
        f"{estimated_compressed_bytes} bytes"
    )
    print(
        f"Compression ratio: "
        f"{compression_ratio:.4f}x"
    )
    print(
        f"Storage reduction: "
        f"{storage_reduction_percent:.2f}%"
    )
    print(
        f"Original median inference time: "
        f"{original_latency:.8f} seconds"
    )
    print(
        f"Compressed median inference time: "
        f"{compressed_latency:.8f} seconds"
    )

    print(f"\nResults: {RESULTS_PATH}")
    print(f"Tensor statistics: {TENSOR_STATS_PATH}")
    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print(f"Forecast graph: {FORECAST_PATH}")
    print(f"RMSE graph: {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
