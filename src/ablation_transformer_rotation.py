from __future__ import annotations

import inspect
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

# Import the entire baseline module instead of individual constants.
# This makes the script more tolerant of variable-name differences.
import transformer_baseline as tb


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "btc_processed.csv"
)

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

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "transformer_quantization_ablation.csv"
)

FIGURE_ACCURACY_PATH = (
    PROJECT_ROOT
    / "figures"
    / "transformer_quantization_ablation_accuracy.png"
)

FIGURE_PRECISION_PATH = (
    PROJECT_ROOT
    / "figures"
    / "transformer_quantization_ablation_precision.png"
)

FIGURE_RMSE_PATH = (
    PROJECT_ROOT
    / "figures"
    / "transformer_quantization_ablation_rmse.png"
)


# ============================================================
# SETTINGS IMPORTED FROM TRANSFORMER BASELINE
# ============================================================

FEATURE_COLUMNS = tb.FEATURE_COLUMNS
TARGET_COLUMN = tb.TARGET_COLUMN

SEQUENCE_LENGTH = tb.SEQUENCE_LENGTH
TRAIN_RATIO = tb.TRAIN_RATIO
VALIDATION_RATIO = tb.VALIDATION_RATIO

MODEL_DIM = tb.MODEL_DIM
NUM_HEADS = tb.NUM_HEADS
FEEDFORWARD_DIM = tb.FEEDFORWARD_DIM
DROPOUT = tb.DROPOUT


# Your working baseline may use either:
# NUM_LAYERS
# or
# NUM_ENCODER_LAYERS
#
# This automatically supports both.

if hasattr(tb, "NUM_LAYERS"):
    NUM_LAYERS = tb.NUM_LAYERS

elif hasattr(tb, "NUM_ENCODER_LAYERS"):
    NUM_LAYERS = tb.NUM_ENCODER_LAYERS

else:
    raise AttributeError(
        "\nCould not find either NUM_LAYERS or "
        "NUM_ENCODER_LAYERS in transformer_baseline.py.\n"
    )


VolatilityTransformer = tb.VolatilityTransformer
create_sequences = tb.create_sequences


# ============================================================
# COMPRESSION SETTINGS
# ============================================================

BLOCK_SIZE = 128


# ============================================================
# FWHT FUNCTIONS
# ============================================================

def next_power_of_two(value: int) -> int:
    """
    Return the next power of 2 greater than
    or equal to value.
    """

    if value <= 0:
        return 1

    return 1 << (value - 1).bit_length()


def fwht(vector: torch.Tensor) -> torch.Tensor:
    """
    Normalized Fast Walsh-Hadamard Transform.

    The input must contain a power-of-two
    number of values.

    Because this is normalized, applying
    the transform twice returns approximately
    the original vector.
    """

    if vector.ndim != 1:
        raise ValueError(
            "FWHT expects a one-dimensional tensor."
        )

    n = vector.numel()

    if n == 0:
        raise ValueError(
            "FWHT received an empty tensor."
        )

    if n & (n - 1):
        raise ValueError(
            "FWHT input length must be a power of two."
        )

    output = vector.clone()

    step = 1

    while step < n:

        reshaped = output.reshape(
            -1,
            step * 2,
        )

        left = reshaped[:, :step].clone()
        right = reshaped[:, step:].clone()

        reshaped[:, :step] = (
            left + right
        )

        reshaped[:, step:] = (
            left - right
        )

        output = reshaped.reshape(-1)

        step *= 2

    output = (
        output
        / math.sqrt(n)
    )

    return output


def inverse_fwht(
    vector: torch.Tensor,
) -> torch.Tensor:
    """
    The normalized Hadamard transform
    is self-inverse.
    """

    return fwht(vector)


# ============================================================
# SYMMETRIC QUANTIZATION
# ============================================================

def symmetric_quantize(
    vector: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    """
    Quantize a vector to the requested bit width
    and reconstruct it back to float32.

    Example:
    8-bit -> qmax = 127
    4-bit -> qmax = 7
    3-bit -> qmax = 3
    """

    if bits < 2:
        raise ValueError(
            "Quantization requires at least 2 bits."
        )

    qmax = (
        2 ** (bits - 1)
    ) - 1

    max_abs = (
        vector
        .abs()
        .max()
    )

    if max_abs.item() == 0:

        return torch.zeros_like(
            vector
        )

    scale = (
        max_abs
        / qmax
    )

    integer_codes = torch.round(
        vector / scale
    )

    integer_codes = torch.clamp(
        integer_codes,
        -qmax,
        qmax,
    )

    reconstructed = (
        integer_codes
        * scale
    )

    return reconstructed


# ============================================================
# QUANTIZE A SINGLE WEIGHT TENSOR
# ============================================================

def quantize_tensor(
    tensor: torch.Tensor,
    bits: int,
    use_rotation: bool,
) -> torch.Tensor:
    """
    Quantize a tensor block-by-block.

    If use_rotation is True:

        original weights
              ↓
             FWHT
              ↓
         quantization
              ↓
         inverse FWHT
              ↓
       reconstructed weights

    Otherwise:

        original weights
              ↓
         quantization
              ↓
       reconstructed weights
    """

    original = (
        tensor
        .detach()
        .cpu()
        .to(torch.float32)
    )

    original_shape = (
        original.shape
    )

    flat = (
        original
        .reshape(-1)
    )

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

        original_length = (
            block.numel()
        )

        # --------------------------------
        # WITH FWHT
        # --------------------------------

        if use_rotation:

            padded_length = (
                next_power_of_two(
                    original_length
                )
            )

            padded = torch.zeros(
                padded_length,
                dtype=torch.float32,
            )

            padded[
                :original_length
            ] = block

            # Step 1: rotation
            rotated = fwht(
                padded
            )

            # Step 2: quantization
            quantized_rotated = (
                symmetric_quantize(
                    rotated,
                    bits,
                )
            )

            # Step 3: inverse rotation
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

        # --------------------------------
        # WITHOUT FWHT
        # --------------------------------

        else:

            reconstructed = (
                symmetric_quantize(
                    block,
                    bits,
                )
            )

        reconstructed_parts.append(
            reconstructed
        )

    reconstructed_flat = torch.cat(
        reconstructed_parts
    )

    reconstructed_flat = (
        reconstructed_flat[
            :flat.numel()
        ]
    )

    reconstructed_tensor = (
        reconstructed_flat.reshape(
            original_shape
        )
    )

    return reconstructed_tensor


# ============================================================
# CHOOSE PARAMETERS TO COMPRESS
# ============================================================

def should_compress_parameter(
    name: str,
    tensor: torch.Tensor,
) -> bool:
    """
    Compress only learned matrix weights.

    We intentionally do NOT compress:

    - biases
    - LayerNorm 1-D parameters
    - positional encoding buffers
    - non-floating tensors

    This is important for the Transformer
    experiment.
    """

    if not tensor.is_floating_point():
        return False

    if tensor.ndim < 2:
        return False

    lower_name = name.lower()

    if "positional_encoding" in lower_name:
        return False

    if "position_encoding" in lower_name:
        return False

    if not name.endswith("weight"):
        return False

    return True


# ============================================================
# COMPRESS MODEL STATE
# ============================================================

def compress_state_dict(
    state_dict: dict[str, torch.Tensor],
    bits: int,
    use_rotation: bool,
) -> dict[str, torch.Tensor]:

    output = {}

    for name, tensor in (
        state_dict.items()
    ):

        if should_compress_parameter(
            name,
            tensor,
        ):

            output[name] = (
                quantize_tensor(
                    tensor=tensor,
                    bits=bits,
                    use_rotation=use_rotation,
                )
                .to(tensor.dtype)
            )

        else:

            output[name] = (
                tensor
                .detach()
                .cpu()
                .clone()
            )

    return output


# ============================================================
# PRINT COMPRESSED PARAMETER LIST
# ============================================================

def print_compression_targets(
    state_dict,
):

    print(
        "\nLearned matrix weights "
        "included in compression:"
    )

    print("-" * 70)

    total_parameters = 0

    for name, tensor in (
        state_dict.items()
    ):

        if should_compress_parameter(
            name,
            tensor,
        ):

            print(
                f"{name:<55}"
                f"{str(tuple(tensor.shape)):>15}"
            )

            total_parameters += (
                tensor.numel()
            )

    print("-" * 70)

    print(
        f"Total quantized parameters: "
        f"{total_parameters:,}"
    )


# ============================================================
# CREATE TRANSFORMER
# ============================================================

def create_model():
    """
    Build the Transformer using the same
    configuration used by transformer_baseline.py.

    inspect.signature is used to make this
    tolerant of small constructor-name differences.
    """

    signature = inspect.signature(
        VolatilityTransformer
    )

    accepted = set(
        signature.parameters.keys()
    )

    possible_arguments = {
        "input_size": len(
            FEATURE_COLUMNS
        ),
        "model_dim": MODEL_DIM,
        "d_model": MODEL_DIM,
        "num_heads": NUM_HEADS,
        "nhead": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "num_encoder_layers": NUM_LAYERS,
        "feedforward_dim": FEEDFORWARD_DIM,
        "dim_feedforward": FEEDFORWARD_DIM,
        "dropout": DROPOUT,
        "sequence_length": SEQUENCE_LENGTH,
        "seq_length": SEQUENCE_LENGTH,
    }

    kwargs = {}

    # Avoid sending two synonyms at once.
    groups = [
        ["input_size"],
        ["model_dim", "d_model"],
        ["num_heads", "nhead"],
        [
            "num_layers",
            "num_encoder_layers",
        ],
        [
            "feedforward_dim",
            "dim_feedforward",
        ],
        ["dropout"],
        [
            "sequence_length",
            "seq_length",
        ],
    ]

    for group in groups:

        for candidate in group:

            if candidate in accepted:

                kwargs[candidate] = (
                    possible_arguments[
                        candidate
                    ]
                )

                break

    try:

        model = (
            VolatilityTransformer(
                **kwargs
            )
        )

    except TypeError as error:

        print(
            "\nCould not automatically "
            "construct Transformer."
        )

        print(
            "\nDetected constructor:"
        )

        print(
            signature
        )

        print(
            "\nArguments attempted:"
        )

        print(
            kwargs
        )

        raise error

    return model


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"],
    )

    df = (
        df
        .sort_values("Date")
        .reset_index(drop=True)
    )

    with SCALER_PATH.open(
        "rb"
    ) as file:

        scaler_bundle = (
            pickle.load(file)
        )

    feature_scaler = (
        scaler_bundle[
            "feature_scaler"
        ]
    )

    target_scaler = (
        scaler_bundle[
            "target_scaler"
        ]
    )

    raw_features = (
        df[
            FEATURE_COLUMNS
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    raw_targets = (
        df[
            [TARGET_COLUMN]
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    dates = (
        df["Date"]
        .to_numpy()
    )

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

    X, y, sequence_dates = (
        create_sequences(
            scaled_features,
            scaled_targets,
            dates,
            SEQUENCE_LENGTH,
        )
    )

    # ========================================================
    # SAME 70 / 15 / 15 CHRONOLOGICAL SPLIT
    # ========================================================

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
        target_scaler
        .inverse_transform(
            y_test
        )
    )

    # ========================================================
    # CLASSIFICATION THRESHOLD
    # TRAINING DATA ONLY
    # ========================================================

    train_end = int(
        len(df)
        * TRAIN_RATIO
    )

    threshold = float(
        df[
            TARGET_COLUMN
        ]
        .iloc[:train_end]
        .median()
    )

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
    )

    return (
        X_test_tensor,
        actual_unscaled,
        test_dates,
        target_scaler,
        threshold,
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    actual,
    target_scaler,
    threshold,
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
        target_scaler
        .inverse_transform(
            prediction_scaled
        )
    )

    actual_flat = (
        actual.reshape(-1)
    )

    predicted_flat = (
        predicted.reshape(-1)
    )

    # ========================================================
    # REGRESSION METRICS
    # ========================================================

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

    # ========================================================
    # BINARY HIGH / LOW VOLATILITY
    # ========================================================

    actual_class = (
        actual_flat
        >= threshold
    ).astype(int)

    predicted_class = (
        predicted_flat
        >= threshold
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


# ============================================================
# STORAGE ESTIMATION
# ============================================================

def estimate_storage_bytes(
    state_dict,
    bits=None,
):
    """
    Estimate parameter storage.

    Original:
        dtype-based actual parameter bytes.

    Quantized:
        learned matrix weights use requested
        bit width.

    Parameters that are not quantized remain
    stored at their original dtype.
    """

    total = 0

    for name, tensor in (
        state_dict.items()
    ):

        if (
            bits is not None
            and
            should_compress_parameter(
                name,
                tensor,
            )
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


# ============================================================
# CREATE FIGURES
# ============================================================

def create_figures(
    results: pd.DataFrame,
):

    # Accuracy
    plt.figure(
        figsize=(12, 6)
    )

    plt.bar(
        results["Model"],
        results[
            "Accuracy_Percent"
        ],
    )

    plt.title(
        "Transformer Accuracy Across Quantization Settings"
    )

    plt.xlabel(
        "Compression Configuration"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_ACCURACY_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # Precision
    plt.figure(
        figsize=(12, 6)
    )

    plt.bar(
        results["Model"],
        results[
            "Precision_Percent"
        ],
    )

    plt.title(
        "Transformer Precision Across Quantization Settings"
    )

    plt.xlabel(
        "Compression Configuration"
    )

    plt.ylabel(
        "Precision (%)"
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_PRECISION_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # RMSE
    plt.figure(
        figsize=(12, 6)
    )

    plt.bar(
        results["Model"],
        results["RMSE"],
    )

    plt.title(
        "Transformer RMSE Across Quantization Settings"
    )

    plt.xlabel(
        "Compression Configuration"
    )

    plt.ylabel(
        "RMSE"
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_RMSE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\nTRANSFORMER QUANTIZATION "
        "AND FWHT ABLATION STUDY"
    )

    print("=" * 75)

    print(
        f"\nDetected Transformer settings:"
    )

    print(
        f"Model dimension:       "
        f"{MODEL_DIM}"
    )

    print(
        f"Attention heads:       "
        f"{NUM_HEADS}"
    )

    print(
        f"Encoder layers:        "
        f"{NUM_LAYERS}"
    )

    print(
        f"Feedforward dimension: "
        f"{FEEDFORWARD_DIM}"
    )

    print(
        f"Dropout:               "
        f"{DROPOUT}"
    )

    print(
        f"Sequence length:       "
        f"{SEQUENCE_LENGTH}"
    )


    # ========================================================
    # CHECK REQUIRED FILES
    # ========================================================

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"\nDataset missing:\n"
            f"{DATA_PATH}"
        )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"\nTransformer model missing:\n"
            f"{MODEL_PATH}\n\n"
            "Run:\n"
            "python src/transformer_baseline.py"
        )

    if not SCALER_PATH.exists():

        raise FileNotFoundError(
            f"\nTransformer scaler missing:\n"
            f"{SCALER_PATH}\n\n"
            "Run:\n"
            "python src/transformer_baseline.py"
        )


    # ========================================================
    # LOAD DATA
    # ========================================================

    (
        X_test,
        actual,
        _test_dates,
        target_scaler,
        threshold,
    ) = load_test_data()

    print(
        f"\nTest observations: "
        f"{len(X_test)}"
    )

    print(
        f"High-volatility threshold: "
        f"{threshold:.8f}"
    )


    # ========================================================
    # LOAD ORIGINAL MODEL PARAMETERS
    # ========================================================

    try:

        original_state = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )

    except TypeError:

        # Compatibility fallback
        # for older PyTorch versions.

        original_state = torch.load(
            MODEL_PATH,
            map_location="cpu",
        )


    print_compression_targets(
        original_state
    )


    # ========================================================
    # VERIFY MODEL ARCHITECTURE
    # ========================================================

    test_model = create_model()

    try:

        test_model.load_state_dict(
            original_state
        )

    except RuntimeError as error:

        print(
            "\nERROR:"
            "\nThe Transformer architecture created "
            "by this script does not match the "
            "saved transformer_baseline.pth model."
        )

        print(
            "\nOriginal error:\n"
        )

        raise error


    # ========================================================
    # ORIGINAL STORAGE
    # ========================================================

    original_storage = (
        estimate_storage_bytes(
            original_state,
            bits=None,
        )
    )

    print(
        f"\nOriginal parameter storage: "
        f"{original_storage:,} bytes"
    )


    # ========================================================
    # EXPERIMENTS
    # ========================================================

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


    # ========================================================
    # RUN ALL EXPERIMENTS
    # ========================================================

    for experiment in experiments:

        print(
            "\n"
            + "=" * 75
        )

        print(
            f"Running: "
            f"{experiment['name']}"
        )

        print(
            "=" * 75
        )


        # ----------------------------------------------------
        # ORIGINAL MODEL
        # ----------------------------------------------------

        if experiment[
            "bits"
        ] is None:

            current_state = (
                original_state
            )


        # ----------------------------------------------------
        # COMPRESSED MODEL
        # ----------------------------------------------------

        else:

            current_state = (
                compress_state_dict(
                    state_dict=(
                        original_state
                    ),
                    bits=(
                        experiment[
                            "bits"
                        ]
                    ),
                    use_rotation=(
                        experiment[
                            "rotation"
                        ]
                    ),
                )
            )


        # ----------------------------------------------------
        # CREATE MODEL
        # ----------------------------------------------------

        model = create_model()

        model.load_state_dict(
            current_state
        )


        # ----------------------------------------------------
        # EVALUATE
        # ----------------------------------------------------

        metrics = evaluate_model(
            model=model,
            X_test=X_test,
            actual=actual,
            target_scaler=target_scaler,
            threshold=threshold,
        )


        # ----------------------------------------------------
        # STORAGE
        # ----------------------------------------------------

        storage_bytes = (
            estimate_storage_bytes(
                original_state,
                bits=(
                    experiment[
                        "bits"
                    ]
                ),
            )
        )

        compression_ratio = (
            original_storage
            / storage_bytes
        )

        storage_reduction = (
            1
            - (
                storage_bytes
                / original_storage
            )
        ) * 100


        # ----------------------------------------------------
        # SAVE ROW
        # ----------------------------------------------------

        row = {

            "Model": (
                experiment[
                    "name"
                ]
            ),

            "Bits": (
                32
                if experiment[
                    "bits"
                ] is None
                else experiment[
                    "bits"
                ]
            ),

            "Rotation": (
                "FWHT"
                if experiment[
                    "rotation"
                ]
                else "None"
            ),

            "Storage_Bytes": (
                storage_bytes
            ),

            "Compression_Ratio": (
                compression_ratio
            ),

            "Storage_Reduction_Percent": (
                storage_reduction
            ),

            **metrics,
        }

        rows.append(
            row
        )


        print(
            f"RMSE:      "
            f"{metrics['RMSE']:.6f}"
        )

        print(
            f"Accuracy:  "
            f"{metrics['Accuracy'] * 100:.2f}%"
        )

        print(
            f"Precision: "
            f"{metrics['Precision'] * 100:.2f}%"
        )

        print(
            f"F1:        "
            f"{metrics['F1'] * 100:.2f}%"
        )

        print(
            f"Storage:   "
            f"{storage_bytes:,} bytes"
        )

        print(
            f"Reduction: "
            f"{storage_reduction:.2f}%"
        )


    # ========================================================
    # RESULTS DATAFRAME
    # ========================================================

    results = pd.DataFrame(
        rows
    )

    results[
        "Accuracy_Percent"
    ] = (
        results[
            "Accuracy"
        ]
        * 100
    )

    results[
        "Precision_Percent"
    ] = (
        results[
            "Precision"
        ]
        * 100
    )

    results[
        "Recall_Percent"
    ] = (
        results[
            "Recall"
        ]
        * 100
    )

    results[
        "F1_Percent"
    ] = (
        results[
            "F1"
        ]
        * 100
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_ACCURACY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )


    # ========================================================
    # DISPLAY FINAL TABLE
    # ========================================================

    display_columns = [

        "Model",

        "RMSE",

        "MAE",

        "R2",

        "Accuracy_Percent",

        "Precision_Percent",

        "Recall_Percent",

        "F1_Percent",

        "Storage_Bytes",

        "Compression_Ratio",

        "Storage_Reduction_Percent",
    ]

    print(
        "\n\nTRANSFORMER ABLATION RESULTS"
    )

    print(
        "=" * 150
    )

    print(
        results[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )


    # ========================================================
    # CREATE GRAPHS
    # ========================================================

    create_figures(
        results
    )


    # ========================================================
    # AUTOMATIC COMPARISON WITH BASELINE
    # ========================================================

    baseline = results.iloc[0]

    print(
        "\n\nCHANGE RELATIVE TO ORIGINAL FP32"
    )

    print(
        "=" * 90
    )

    for index in range(
        1,
        len(results),
    ):

        row = results.iloc[
            index
        ]

        accuracy_change = (
            row[
                "Accuracy_Percent"
            ]
            - baseline[
                "Accuracy_Percent"
            ]
        )

        precision_change = (
            row[
                "Precision_Percent"
            ]
            - baseline[
                "Precision_Percent"
            ]
        )

        rmse_change = (
            row["RMSE"]
            - baseline["RMSE"]
        )

        print(
            f"\n{row['Model']}"
        )

        print(
            f"Accuracy change:  "
            f"{accuracy_change:+.2f} "
            f"percentage points"
        )

        print(
            f"Precision change: "
            f"{precision_change:+.2f} "
            f"percentage points"
        )

        print(
            f"RMSE change:      "
            f"{rmse_change:+.8f}"
        )

        print(
            f"Storage reduction:"
            f" "
            f"{row['Storage_Reduction_Percent']:.2f}%"
        )


    # ========================================================
    # COMPLETE
    # ========================================================

    print(
        "\n\nExperiment complete."
    )

    print(
        f"\nResults:\n"
        f"{RESULTS_PATH}"
    )

    print(
        f"\nAccuracy figure:\n"
        f"{FIGURE_ACCURACY_PATH}"
    )

    print(
        f"\nPrecision figure:\n"
        f"{FIGURE_PRECISION_PATH}"
    )

    print(
        f"\nRMSE figure:\n"
        f"{FIGURE_RMSE_PATH}"
    )


if __name__ == "__main__":
    main()
