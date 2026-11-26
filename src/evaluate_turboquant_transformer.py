from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from transformer_baseline import (
    FEATURE_COLUMNS,
    MODEL_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    FEEDFORWARD_DIM,
    DROPOUT,
    SEQUENCE_LENGTH,
    TARGET_COLUMN,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    VolatilityTransformer,
    create_sequences,
)

from turboquant_cpu import (
    BLOCK_SIZE,
    compress_state_dict,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "btc_processed.csv"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "transformer_baseline.pth"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "transformer_scaler.pkl"
)

COMPRESSED_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "turboquant_transformer_reconstructed.pth"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_transformer_results.csv"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_transformer_predictions.csv"
)


def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def calculate_metrics(
    actual,
    predicted,
):
    actual = actual.reshape(-1)
    predicted = predicted.reshape(-1)

    rmse = float(
        np.sqrt(
            mean_squared_error(
                actual,
                predicted,
            )
        )
    )

    mae = float(
        mean_absolute_error(
            actual,
            predicted,
        )
    )

    r2 = float(
        r2_score(
            actual,
            predicted,
        )
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def create_model():
    return VolatilityTransformer(
        input_size=len(FEATURE_COLUMNS),
        model_dim=MODEL_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        dropout=DROPOUT,
    )


def load_test_data():
    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"],
    )

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    with SCALER_PATH.open("rb") as file:
        scaler_bundle = pickle.load(file)

    feature_scaler = scaler_bundle[
        "feature_scaler"
    ]

    target_scaler = scaler_bundle[
        "target_scaler"
    ]

    raw_features = df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float64)

    raw_targets = df[
        [TARGET_COLUMN]
    ].to_numpy(dtype=np.float64)

    dates = df["Date"].to_numpy()

    scaled_features = (
        feature_scaler.transform(
            raw_features
        )
    )

    scaled_targets = (
        target_scaler.transform(
            raw_targets
        )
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
        validation_end
        - SEQUENCE_LENGTH
    )

    X_test = X[
        sequence_validation_end:
    ]

    y_test = y[
        sequence_validation_end:
    ]

    test_dates = sequence_dates[
        sequence_validation_end:
    ]

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
    )

    actual_unscaled = (
        target_scaler.inverse_transform(
            y_test
        )
    )

    return (
        X_test_tensor,
        actual_unscaled,
        test_dates,
        target_scaler,
    )


def predict_model(
    model,
    X_test,
    target_scaler,
    device,
):
    model = model.to(device)
    model.eval()

    X_device = X_test.to(device)

    timings = []

    final_prediction = None

    with torch.no_grad():
        for _ in range(5):
            _ = model(X_device)

        for _ in range(30):
            start = time.perf_counter()

            prediction = model(
                X_device
            )

            timings.append(
                time.perf_counter() - start
            )

            final_prediction = prediction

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

    median_time = float(
        np.median(timings)
    )

    return (
        prediction_unscaled,
        median_time,
    )


def main():
    device = select_device()

    print(
        "TurboQuant Transformer experiment"
    )

    print("=" * 50)

    (
        X_test,
        actual_values,
        test_dates,
        target_scaler,
    ) = load_test_data()

    original_state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    original_model = create_model()

    original_model.load_state_dict(
        original_state
    )

    reconstructed_state, stats = (
        compress_state_dict(
            state_dict=original_state,
            block_size=BLOCK_SIZE,
            compress_biases=False,
        )
    )

    compressed_model = create_model()

    compressed_model.load_state_dict(
        reconstructed_state
    )

    torch.save(
        reconstructed_state,
        COMPRESSED_MODEL_PATH,
    )

    (
        original_predictions,
        original_time,
    ) = predict_model(
        original_model,
        X_test,
        target_scaler,
        device,
    )

    (
        compressed_predictions,
        compressed_time,
    ) = predict_model(
        compressed_model,
        X_test,
        target_scaler,
        device,
    )

    original_metrics = calculate_metrics(
        actual_values,
        original_predictions,
    )

    compressed_metrics = calculate_metrics(
        actual_values,
        compressed_predictions,
    )

    original_bytes = sum(
        stat.original_bytes
        for stat in stats
    )

    compressed_bytes = sum(
        stat.estimated_compressed_bytes
        for stat in stats
    )

    compression_ratio = (
        original_bytes
        / compressed_bytes
    )

    storage_reduction = (
        1
        - compressed_bytes
        / original_bytes
    ) * 100

    results = pd.DataFrame(
        [
            {
                "Model": "Original Transformer",
                "Quantization_Bits": 32,
                "Parameter_Storage_Bytes": original_bytes,
                "Compression_Ratio": 1.0,
                "Storage_Reduction_Percent": 0.0,
                "Inference_Time_Seconds": original_time,
                **original_metrics,
            },
            {
                "Model": "TurboQuant-Inspired Transformer",
                "Quantization_Bits": 3,
                "Parameter_Storage_Bytes": compressed_bytes,
                "Compression_Ratio": compression_ratio,
                "Storage_Reduction_Percent": storage_reduction,
                "Inference_Time_Seconds": compressed_time,
                **compressed_metrics,
            },
        ]
    )

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )

    predictions = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                test_dates
            ),
            "Actual_Volatility": (
                actual_values.reshape(-1)
            ),
            "Original_Transformer_Prediction": (
                original_predictions.reshape(-1)
            ),
            "TurboQuant_Transformer_Prediction": (
                compressed_predictions.reshape(-1)
            ),
        }
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    print("\nResults")
    print("-" * 50)

    print(
        results.to_string(
            index=False
        )
    )

    print(
        f"\nCompression ratio: "
        f"{compression_ratio:.4f}x"
    )

    print(
        f"Storage reduction: "
        f"{storage_reduction:.2f}%"
    )

    print(
        f"\nSaved to: "
        f"{RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()

