from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "btc_processed.csv"

ORIGINAL_MODEL_PATH = (
    PROJECT_ROOT / "models" / "lstm_baseline.pth"
)

SCALER_PATH = (
    PROJECT_ROOT / "models" / "lstm_scaler.pkl"
)

EDGE_MODEL_PATH = (
    PROJECT_ROOT
    / "edge_models"
    / "lstm_fp32_torchscript.pt"
)


SEQUENCE_LENGTH = 14
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

HIDDEN_SIZE = 32
NUM_LAYERS = 1


class VolatilityLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=5,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
        )

        self.output_layer = nn.Linear(
            HIDDEN_SIZE,
            1,
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_time_step = output[:, -1, :]

        return self.output_layer(
            last_time_step
        )


def create_sequences(
    features,
    targets,
    dates,
    sequence_length,
):

    sequences = []
    sequence_targets = []
    sequence_dates = []

    for end_index in range(
        sequence_length,
        len(features),
    ):

        start_index = (
            end_index - sequence_length
        )

        sequences.append(
            features[start_index:end_index]
        )

        sequence_targets.append(
            targets[end_index]
        )

        sequence_dates.append(
            dates[end_index]
        )

    return (
        np.asarray(
            sequences,
            dtype=np.float32,
        ),
        np.asarray(
            sequence_targets,
            dtype=np.float32,
        ).reshape(-1, 1),
        np.asarray(sequence_dates),
    )


def calculate_metrics(actual, predicted):

    actual = actual.reshape(-1)
    predicted = predicted.reshape(-1)

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted,
        )
    )

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    r2 = r2_score(
        actual,
        predicted,
    )

    return rmse, mae, r2


print("\nFP32 EDGE VALIDATION")
print("=" * 60)


# --------------------------------------------------
# Load saved preprocessing objects
# --------------------------------------------------

print("\nLoading saved scalers...")

with open(SCALER_PATH, "rb") as f:
    scaler_data = pickle.load(f)

feature_scaler = scaler_data[
    "feature_scaler"
]

target_scaler = scaler_data[
    "target_scaler"
]

feature_columns = scaler_data[
    "feature_columns"
]

target_column = scaler_data[
    "target_column"
]

print("Feature columns:")
for column in feature_columns:
    print(" -", column)

print("Target:", target_column)


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

print("\nLoading Bitcoin dataset...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"],
)

df = df.sort_values(
    "Date"
).reset_index(drop=True)

raw_features = df[
    feature_columns
].to_numpy(dtype=np.float64)

raw_targets = df[
    [target_column]
].to_numpy(dtype=np.float64)

dates = df["Date"].to_numpy()


# --------------------------------------------------
# Use ORIGINAL saved scalers
# --------------------------------------------------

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


# --------------------------------------------------
# Recreate sequences
# --------------------------------------------------

X, y, sequence_dates = create_sequences(
    scaled_features,
    scaled_targets,
    dates,
    SEQUENCE_LENGTH,
)


total_rows = len(df)

train_end = int(
    total_rows * TRAIN_RATIO
)

validation_end = int(
    total_rows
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


X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32,
)


print(
    "\nReal test sequences:",
    len(X_test_tensor),
)

print(
    "Input shape:",
    tuple(X_test_tensor.shape),
)


# --------------------------------------------------
# Load original PyTorch model
# --------------------------------------------------

print(
    "\nLoading original FP32 model..."
)

original_model = VolatilityLSTM()

original_state = torch.load(
    ORIGINAL_MODEL_PATH,
    map_location="cpu",
    weights_only=True,
)

original_model.load_state_dict(
    original_state
)

original_model.eval()


# --------------------------------------------------
# Load exported edge model
# --------------------------------------------------

print(
    "Loading TorchScript edge model..."
)

edge_model = torch.jit.load(
    str(EDGE_MODEL_PATH),
    map_location="cpu",
)

edge_model.eval()


# --------------------------------------------------
# Run both models
# --------------------------------------------------

print(
    "\nRunning both models "
    "on the real test set..."
)

with torch.no_grad():

    original_scaled = (
        original_model(
            X_test_tensor
        )
        .cpu()
        .numpy()
    )

    edge_scaled = (
        edge_model(
            X_test_tensor
        )
        .cpu()
        .numpy()
    )


# --------------------------------------------------
# Compare scaled predictions
# --------------------------------------------------

absolute_difference = np.abs(
    original_scaled
    - edge_scaled
)

max_difference = float(
    absolute_difference.max()
)

mean_difference = float(
    absolute_difference.mean()
)


print(
    "\nMaximum scaled prediction difference:",
    f"{max_difference:.12f}",
)

print(
    "Mean scaled prediction difference:",
    f"{mean_difference:.12f}",
)


# --------------------------------------------------
# Convert predictions back to volatility scale
# --------------------------------------------------

actual_values = (
    target_scaler.inverse_transform(
        y_test
    )
)

original_predictions = (
    target_scaler.inverse_transform(
        original_scaled
    )
)

edge_predictions = (
    target_scaler.inverse_transform(
        edge_scaled
    )
)


# --------------------------------------------------
# Calculate forecasting metrics
# --------------------------------------------------

original_rmse, original_mae, original_r2 = (
    calculate_metrics(
        actual_values,
        original_predictions,
    )
)

edge_rmse, edge_mae, edge_r2 = (
    calculate_metrics(
        actual_values,
        edge_predictions,
    )
)


print("\nForecasting metrics")
print("-" * 60)

print(
    f"Original FP32 RMSE: "
    f"{original_rmse:.10f}"
)

print(
    f"Edge FP32 RMSE:     "
    f"{edge_rmse:.10f}"
)

print()

print(
    f"Original FP32 MAE:  "
    f"{original_mae:.10f}"
)

print(
    f"Edge FP32 MAE:      "
    f"{edge_mae:.10f}"
)

print()

print(
    f"Original FP32 R²:   "
    f"{original_r2:.10f}"
)

print(
    f"Edge FP32 R²:       "
    f"{edge_r2:.10f}"
)


# --------------------------------------------------
# Check prediction difference after inverse scaling
# --------------------------------------------------

real_scale_difference = np.abs(
    original_predictions
    - edge_predictions
)

print(
    "\nMaximum real-scale prediction difference:",
    f"{real_scale_difference.max():.12f}",
)


# --------------------------------------------------
# Validation decision
# --------------------------------------------------

tolerance = 1e-6

if max_difference <= tolerance:

    print("\n" + "=" * 60)

    print(
        "PASS: FP32 EDGE MODEL VALIDATED"
    )

    print(
        "The TorchScript model reproduces "
        "the original LSTM predictions."
    )

    print("=" * 60)

else:

    print("\n" + "=" * 60)

    print(
        "WARNING: VALIDATION DIFFERENCE "
        "EXCEEDS TOLERANCE"
    )

    print("=" * 60)


# --------------------------------------------------
# Show first five predictions
# --------------------------------------------------

print("\nFirst five test predictions")
print("-" * 60)

for i in range(min(5, len(test_dates))):

    print(
        f"{pd.Timestamp(test_dates[i]).date()} | "
        f"Actual: "
        f"{actual_values[i, 0]:.8f} | "
        f"Original: "
        f"{original_predictions[i, 0]:.8f} | "
        f"Edge: "
        f"{edge_predictions[i, 0]:.8f}"
    )
