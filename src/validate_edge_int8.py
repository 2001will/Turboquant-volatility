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


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "btc_processed.csv"
)

FP32_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "lstm_baseline.pth"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "lstm_scaler.pkl"
)

INT8_MODEL_PATH = (
    PROJECT_ROOT
    / "edge_models"
    / "lstm_int8_torchscript.pt"
)


# ============================================================
# MODEL SETTINGS
# ============================================================

SEQUENCE_LENGTH = 14

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

INPUT_SIZE = 5
HIDDEN_SIZE = 32
NUM_LAYERS = 1


# ============================================================
# ORIGINAL FP32 MODEL DEFINITION
# ============================================================

class VolatilityLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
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

        prediction = self.output_layer(
            last_time_step
        )

        return prediction


# ============================================================
# CREATE TIME-SERIES SEQUENCES
# ============================================================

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
            end_index
            - sequence_length
        )

        sequences.append(
            features[
                start_index:end_index
            ]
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
        np.asarray(
            sequence_dates
        ),
    )


# ============================================================
# FORECASTING METRICS
# ============================================================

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


# ============================================================
# START VALIDATION
# ============================================================

print()
print("=" * 65)
print("FP32 vs INT8 LSTM EDGE VALIDATION")
print("=" * 65)


# ============================================================
# LOAD SAVED SCALERS
# ============================================================

print("\nLoading saved preprocessing objects...")

with open(
    SCALER_PATH,
    "rb",
) as file:

    scaler_data = pickle.load(
        file
    )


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


print("\nFeatures:")

for feature in feature_columns:

    print(
        f" - {feature}"
    )


print(
    f"\nTarget: {target_column}"
)


# ============================================================
# LOAD BITCOIN DATA
# ============================================================

print("\nLoading Bitcoin dataset...")

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"],
)

df = df.sort_values(
    "Date"
).reset_index(
    drop=True
)


raw_features = df[
    feature_columns
].to_numpy(
    dtype=np.float64
)


raw_targets = df[
    [target_column]
].to_numpy(
    dtype=np.float64
)


dates = df[
    "Date"
].to_numpy()


print(
    f"Dataset rows: {len(df)}"
)


# ============================================================
# APPLY ORIGINAL SAVED SCALERS
# ============================================================

print(
    "\nApplying original training scalers..."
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


# ============================================================
# RECREATE ORIGINAL SEQUENCES
# ============================================================

X, y, sequence_dates = (
    create_sequences(
        scaled_features,
        scaled_targets,
        dates,
        SEQUENCE_LENGTH,
    )
)


# ============================================================
# RECREATE ORIGINAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

total_rows = len(df)


train_end = int(
    total_rows
    * TRAIN_RATIO
)


validation_end = int(
    total_rows
    * (
        TRAIN_RATIO
        + VALIDATION_RATIO
    )
)


sequence_train_end = (
    train_end
    - SEQUENCE_LENGTH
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


print()
print("Test-set information")
print("-" * 65)

print(
    f"Test sequences: {len(X_test)}"
)

print(
    f"Sequence length: {SEQUENCE_LENGTH}"
)

print(
    f"Features per time step: "
    f"{len(feature_columns)}"
)

print(
    f"Input shape: {X_test.shape}"
)


# ============================================================
# CONVERT TEST SET TO PYTORCH TENSOR
# ============================================================

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32,
)


# ============================================================
# LOAD ORIGINAL FP32 MODEL
# ============================================================

print(
    "\nLoading original FP32 LSTM..."
)


fp32_model = VolatilityLSTM()


fp32_state = torch.load(
    FP32_MODEL_PATH,
    map_location="cpu",
    weights_only=True,
)


fp32_model.load_state_dict(
    fp32_state
)


fp32_model.eval()


print(
    "Original FP32 model loaded."
)


# ============================================================
# LOAD INT8 EDGE MODEL
# ============================================================

print(
    "\nLoading INT8 TorchScript model..."
)


int8_model = torch.jit.load(
    str(INT8_MODEL_PATH),
    map_location="cpu",
)


int8_model.eval()


print(
    "INT8 model loaded."
)


# ============================================================
# RUN BOTH MODELS ON SAME TEST DATA
# ============================================================

print()
print(
    "Running FP32 and INT8 models "
    "on the same Bitcoin test set..."
)


with torch.no_grad():

    fp32_predictions_scaled = (
        fp32_model(
            X_test_tensor
        )
        .cpu()
        .numpy()
    )


    int8_predictions_scaled = (
        int8_model(
            X_test_tensor
        )
        .cpu()
        .numpy()
    )


# ============================================================
# COMPARE RAW MODEL OUTPUTS
# ============================================================

scaled_difference = np.abs(
    fp32_predictions_scaled
    - int8_predictions_scaled
)


max_scaled_difference = float(
    scaled_difference.max()
)


mean_scaled_difference = float(
    scaled_difference.mean()
)


print()
print("Prediction differences")
print("-" * 65)


print(
    "Maximum scaled difference: "
    f"{max_scaled_difference:.12f}"
)


print(
    "Mean scaled difference:    "
    f"{mean_scaled_difference:.12f}"
)


# ============================================================
# RETURN TO ORIGINAL VOLATILITY SCALE
# ============================================================

actual_values = (
    target_scaler.inverse_transform(
        y_test
    )
)


fp32_predictions = (
    target_scaler.inverse_transform(
        fp32_predictions_scaled
    )
)


int8_predictions = (
    target_scaler.inverse_transform(
        int8_predictions_scaled
    )
)


# ============================================================
# CALCULATE REAL-SCALE DIFFERENCE
# ============================================================

real_scale_difference = np.abs(
    fp32_predictions
    - int8_predictions
)


max_real_difference = float(
    real_scale_difference.max()
)


mean_real_difference = float(
    real_scale_difference.mean()
)


print()
print(
    "Maximum real-scale difference: "
    f"{max_real_difference:.12f}"
)


print(
    "Mean real-scale difference:    "
    f"{mean_real_difference:.12f}"
)


# ============================================================
# CALCULATE FP32 METRICS
# ============================================================

fp32_metrics = calculate_metrics(
    actual_values,
    fp32_predictions,
)


# ============================================================
# CALCULATE INT8 METRICS
# ============================================================

int8_metrics = calculate_metrics(
    actual_values,
    int8_predictions,
)


# ============================================================
# PRINT METRIC COMPARISON
# ============================================================

print()
print("=" * 65)
print("FORECASTING PERFORMANCE")
print("=" * 65)


print(
    f"{'Metric':<15}"
    f"{'FP32':>20}"
    f"{'INT8':>20}"
)


print("-" * 65)


print(
    f"{'RMSE':<15}"
    f"{fp32_metrics['RMSE']:>20.10f}"
    f"{int8_metrics['RMSE']:>20.10f}"
)


print(
    f"{'MAE':<15}"
    f"{fp32_metrics['MAE']:>20.10f}"
    f"{int8_metrics['MAE']:>20.10f}"
)


print(
    f"{'R2':<15}"
    f"{fp32_metrics['R2']:>20.10f}"
    f"{int8_metrics['R2']:>20.10f}"
)


# ============================================================
# CALCULATE PERCENTAGE CHANGE
# ============================================================

rmse_change = (
    (
        int8_metrics["RMSE"]
        - fp32_metrics["RMSE"]
    )
    / fp32_metrics["RMSE"]
) * 100


mae_change = (
    (
        int8_metrics["MAE"]
        - fp32_metrics["MAE"]
    )
    / fp32_metrics["MAE"]
) * 100


print()
print("Change after INT8 quantization")
print("-" * 65)


print(
    f"RMSE change: "
    f"{rmse_change:+.4f}%"
)


print(
    f"MAE change:  "
    f"{mae_change:+.4f}%"
)


# ============================================================
# MODEL FILE SIZE COMPARISON
# ============================================================

FP32_EDGE_PATH = (
    PROJECT_ROOT
    / "edge_models"
    / "lstm_fp32_torchscript.pt"
)


fp32_size = (
    FP32_EDGE_PATH.stat().st_size
)


int8_size = (
    INT8_MODEL_PATH.stat().st_size
)


size_reduction = (
    1
    - (
        int8_size
        / fp32_size
    )
) * 100


print()
print("=" * 65)
print("DEPLOYMENT FILE SIZE")
print("=" * 65)


print(
    f"FP32 model: "
    f"{fp32_size:,} bytes "
    f"({fp32_size / 1024:.2f} KB)"
)


print(
    f"INT8 model: "
    f"{int8_size:,} bytes "
    f"({int8_size / 1024:.2f} KB)"
)


print(
    f"Actual file-size reduction: "
    f"{size_reduction:.2f}%"
)


# ============================================================
# SHOW FIRST 10 PREDICTIONS
# ============================================================

print()
print("=" * 65)
print("FIRST 10 TEST PREDICTIONS")
print("=" * 65)


print(
    f"{'Date':<15}"
    f"{'Actual':>15}"
    f"{'FP32':>15}"
    f"{'INT8':>15}"
)


print("-" * 65)


for i in range(
    min(
        10,
        len(test_dates),
    )
):

    date = pd.Timestamp(
        test_dates[i]
    ).date()


    print(
        f"{str(date):<15}"
        f"{actual_values[i, 0]:>15.8f}"
        f"{fp32_predictions[i, 0]:>15.8f}"
        f"{int8_predictions[i, 0]:>15.8f}"
    )


# ============================================================
# FINAL STATUS
# ============================================================

print()
print("=" * 65)

print(
    "INT8 EDGE VALIDATION COMPLETED"
)

print("-" * 65)

print(
    "The original FP32 and genuine INT8 "
    "models were evaluated on the same "
    "Bitcoin test sequences."
)

print()

print(
    "The next decision should be based on "
    "the forecasting-performance difference "
    "and actual deployment measurements."
)

print("=" * 65)
