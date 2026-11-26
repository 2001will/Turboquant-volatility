from __future__ import annotations

import math
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "btc_processed.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "lstm_baseline.pth"
SCALER_PATH = PROJECT_ROOT / "models" / "lstm_scaler.pkl"

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "lstm_quantization_ablation.csv"
)

FIGURE_PATH = (
    PROJECT_ROOT
    / "figures"
    / "lstm_quantization_ablation.png"
)

BLOCK_SIZE = 128


def next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def fwht(vector: torch.Tensor) -> torch.Tensor:
    if vector.ndim != 1:
        raise ValueError("FWHT expects 1-D input.")

    n = vector.numel()

    if n == 0 or n & (n - 1):
        raise ValueError(
            "FWHT length must be a power of two."
        )

    output = vector.clone()
    step = 1

    while step < n:
        reshaped = output.reshape(-1, step * 2)

        left = reshaped[:, :step].clone()
        right = reshaped[:, step:].clone()

        reshaped[:, :step] = left + right
        reshaped[:, step:] = left - right

        output = reshaped.reshape(-1)

        step *= 2

    return output / math.sqrt(n)


def inverse_fwht(vector: torch.Tensor) -> torch.Tensor:
    return fwht(vector)


def symmetric_quantize(
    vector: torch.Tensor,
    bits: int,
) -> torch.Tensor:

    if bits < 2:
        raise ValueError("bits must be at least 2.")

    qmax = (2 ** (bits - 1)) - 1

    max_abs = vector.abs().max()

    if max_abs.item() == 0:
        return torch.zeros_like(vector)

    scale = max_abs / qmax

    integer_codes = torch.round(
        vector / scale
    ).clamp(
        -qmax,
        qmax,
    )

    reconstructed = (
        integer_codes * scale
    )

    return reconstructed


def quantize_tensor(
    tensor: torch.Tensor,
    bits: int,
    use_rotation: bool,
) -> torch.Tensor:

    original = (
        tensor
        .detach()
        .cpu()
        .to(torch.float32)
    )

    flat = original.reshape(-1)

    reconstructed_parts = []

    for start in range(
        0,
        flat.numel(),
        BLOCK_SIZE,
    ):
        block = flat[
            start:
            start + BLOCK_SIZE
        ]

        original_length = block.numel()

        if use_rotation:
            padded_length = next_power_of_two(
                original_length
            )

            padded = torch.zeros(
                padded_length,
                dtype=torch.float32,
            )

            padded[:original_length] = block

            rotated = fwht(padded)

            quantized_rotated = symmetric_quantize(
                rotated,
                bits,
            )

            reconstructed_padded = (
                inverse_fwht(
                    quantized_rotated
                )
            )

            reconstructed = (
                reconstructed_padded[
                    :original_length
                ]
            )

        else:
            reconstructed = symmetric_quantize(
                block,
                bits,
            )

        reconstructed_parts.append(
            reconstructed
        )

    reconstructed_flat = torch.cat(
        reconstructed_parts
    )[:flat.numel()]

    return reconstructed_flat.reshape(
        original.shape
    )


def compress_state_dict(
    state_dict: dict[str, torch.Tensor],
    bits: int,
    use_rotation: bool,
) -> dict[str, torch.Tensor]:

    output = {}

    for name, tensor in state_dict.items():

        # Compress matrix weights only.
        if (
            tensor.is_floating_point()
            and tensor.ndim >= 2
        ):
            output[name] = quantize_tensor(
                tensor=tensor,
                bits=bits,
                use_rotation=use_rotation,
            ).to(tensor.dtype)

        else:
            output[name] = (
                tensor.detach().cpu().clone()
            )

    return output


def create_model() -> VolatilityLSTM:
    return VolatilityLSTM(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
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
    ].to_numpy(
        dtype=np.float64
    )

    raw_targets = df[
        [TARGET_COLUMN]
    ].to_numpy(
        dtype=np.float64
    )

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
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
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

    actual_unscaled = (
        target_scaler.inverse_transform(
            y_test
        )
    )

    # Classification threshold from training data only.
    train_end = int(
        len(df) * TRAIN_RATIO
    )

    threshold = float(
        df[
            TARGET_COLUMN
        ]
        .iloc[:train_end]
        .median()
    )

    return (
        torch.tensor(
            X_test,
            dtype=torch.float32,
        ),
        actual_unscaled,
        test_dates,
        target_scaler,
        threshold,
    )


def evaluate_model(
    model: torch.nn.Module,
    X_test: torch.Tensor,
    actual: np.ndarray,
    target_scaler,
    threshold: float,
):

    model.eval()

    with torch.no_grad():
        prediction_scaled = (
            model(X_test)
            .detach()
            .cpu()
            .numpy()
        )

    predicted = (
        target_scaler.inverse_transform(
            prediction_scaled
        )
    )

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

    actual_class = (
        actual_flat >= threshold
    ).astype(int)

    predicted_class = (
        predicted_flat >= threshold
    ).astype(int)

    accuracy = float(
        accuracy_score(
            actual_class,
            predicted_class,
        )
    )

    precision = float(
        precision_score(
            actual_class,
            predicted_class,
            zero_division=0,
        )
    )

    recall = float(
        recall_score(
            actual_class,
            predicted_class,
            zero_division=0,
        )
    )

    f1 = float(
        f1_score(
            actual_class,
            predicted_class,
            zero_division=0,
        )
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def estimate_storage_bytes(
    state_dict: dict[str, torch.Tensor],
    bits: int | None,
) -> int:

    total = 0

    for tensor in state_dict.values():

        if (
            bits is not None
            and tensor.is_floating_point()
            and tensor.ndim >= 2
        ):
            total += math.ceil(
                tensor.numel()
                * bits
                / 8
            )

        else:
            total += (
                tensor.numel()
                * tensor.element_size()
            )

    return total


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing model: {MODEL_PATH}"
        )

    (
        X_test,
        actual,
        _test_dates,
        target_scaler,
        threshold,
    ) = load_test_data()

    original_state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    experiments = [
        {
            "name": "Original FP32",
            "bits": None,
            "rotation": False,
        },
        {
            "name": "8-bit Quantization",
            "bits": 8,
            "rotation": False,
        },
        {
            "name": "8-bit FWHT",
            "bits": 8,
            "rotation": True,
        },
        {
            "name": "4-bit Quantization",
            "bits": 4,
            "rotation": False,
        },
        {
            "name": "4-bit FWHT",
            "bits": 4,
            "rotation": True,
        },
        {
            "name": "3-bit Quantization",
            "bits": 3,
            "rotation": False,
        },
        {
            "name": "3-bit FWHT",
            "bits": 3,
            "rotation": True,
        },
    ]

    rows = []

    for experiment in experiments:

        print(
            f"Running: "
            f"{experiment['name']}"
        )

        if experiment["bits"] is None:
            current_state = original_state

        else:
            current_state = (
                compress_state_dict(
                    state_dict=original_state,
                    bits=experiment["bits"],
                    use_rotation=(
                        experiment["rotation"]
                    ),
                )
            )

        model = create_model()

        model.load_state_dict(
            current_state
        )

        metrics = evaluate_model(
            model=model,
            X_test=X_test,
            actual=actual,
            target_scaler=target_scaler,
            threshold=threshold,
        )

        storage_bytes = (
            estimate_storage_bytes(
                state_dict=original_state,
                bits=experiment["bits"],
            )
        )

        original_storage = (
            estimate_storage_bytes(
                state_dict=original_state,
                bits=None,
            )
        )

        compression_ratio = (
            original_storage
            / storage_bytes
        )

        storage_reduction = (
            1
            - storage_bytes
            / original_storage
        ) * 100

        rows.append(
            {
                "Model": experiment["name"],
                "Bits": (
                    32
                    if experiment["bits"] is None
                    else experiment["bits"]
                ),
                "Rotation": (
                    "FWHT"
                    if experiment["rotation"]
                    else "None"
                ),
                "Storage_Bytes": storage_bytes,
                "Compression_Ratio": (
                    compression_ratio
                ),
                "Storage_Reduction_Percent": (
                    storage_reduction
                ),
                **metrics,
            }
        )

    results = pd.DataFrame(rows)

    results[
        "Accuracy_Percent"
    ] = results["Accuracy"] * 100

    results[
        "Precision_Percent"
    ] = results["Precision"] * 100

    results[
        "Recall_Percent"
    ] = results["Recall"] * 100

    results[
        "F1_Percent"
    ] = results["F1"] * 100

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )

    print("\nABLATION RESULTS")
    print("=" * 120)

    display_columns = [
        "Model",
        "Bits",
        "Rotation",
        "RMSE",
        "Accuracy_Percent",
        "Precision_Percent",
        "F1_Percent",
        "Storage_Bytes",
        "Compression_Ratio",
        "Storage_Reduction_Percent",
    ]

    print(
        results[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.4f}"
            ),
        )
    )

    # Plot accuracy.
    plt.figure(
        figsize=(12, 6)
    )

    plt.bar(
        results["Model"],
        results["Accuracy_Percent"],
    )

    plt.title(
        "LSTM Accuracy Across Quantization Settings"
    )

    plt.xlabel("Compression Method")
    plt.ylabel("Accuracy (%)")

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nResults saved to: "
        f"{RESULTS_PATH}"
    )

    print(
        f"Figure saved to: "
        f"{FIGURE_PATH}"
    )


if __name__ == "__main__":
    main()
