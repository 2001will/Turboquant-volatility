
from pathlib import Path
import sys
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

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "btc_processed.csv"
SCALER_PATH = ROOT / "models" / "lstm_scaler.pkl"
FP32_PATH = ROOT / "models" / "lstm_baseline.pth"
INT8_PATH = ROOT / "edge_models" / "lstm_int8_torchscript.pt"
PACKED_PATH = ROOT / "edge_models" / "lstm_4bit_direct_packed.bin"

RESULTS_DIR = ROOT / "results" / "edge_benchmarks"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = RESULTS_DIR / "lstm_4bit_direct_validation_metrics.csv"
PREDICTIONS_PATH = RESULTS_DIR / "lstm_4bit_direct_test_predictions.csv"

SEQUENCE_LENGTH = 14
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

torch.set_num_threads(1)

# ============================================================
# IMPORT PACKED MODEL LOADER
# ============================================================

sys.path.insert(0, str(ROOT / "src"))

from export_turboquant_4bit_direct import load_direct_model as load_packed_model


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class VolatilityLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
        )

        self.output_layer = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.output_layer(output[:, -1, :])


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    return {
        "RMSE": float(np.sqrt(
            mean_squared_error(actual, predicted)
        )),
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "R2": float(
            r2_score(actual, predicted)
        ),
    }


# ============================================================
# CREATE ORIGINAL TIME-SERIES SEQUENCES
# ============================================================

def create_sequences(features, targets, dates, length):

    X, y, sequence_dates = [], [], []

    for end_index in range(length, len(features)):

        X.append(features[end_index-length:end_index])
        y.append(targets[end_index])
        sequence_dates.append(dates[end_index])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32).reshape(-1, 1),
        np.asarray(sequence_dates),
    )


# ============================================================
# LOAD ORIGINAL PREPROCESSING
# ============================================================

print("=" * 70)
print("TURBOQUANT DIRECT 4-BIT FORECASTING VALIDATION")
print("=" * 70)

with open(SCALER_PATH, "rb") as file:
    scaler_data = pickle.load(file)

feature_scaler = scaler_data["feature_scaler"]
target_scaler = scaler_data["target_scaler"]
feature_columns = scaler_data["feature_columns"]
target_column = scaler_data["target_column"]

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

raw_features = df[feature_columns].to_numpy(dtype=np.float64)
raw_targets = df[[target_column]].to_numpy(dtype=np.float64)
dates = df["Date"].to_numpy()

scaled_features = feature_scaler.transform(raw_features)
scaled_targets = target_scaler.transform(raw_targets)

X, y, sequence_dates = create_sequences(
    scaled_features,
    scaled_targets,
    dates,
    SEQUENCE_LENGTH,
)

total_rows = len(df)
train_end = int(total_rows * TRAIN_RATIO)
validation_end = int(
    total_rows * (TRAIN_RATIO + VALIDATION_RATIO)
)

sequence_validation_end = validation_end - SEQUENCE_LENGTH

X_test = X[sequence_validation_end:]
y_test = y[sequence_validation_end:]
test_dates = sequence_dates[sequence_validation_end:]

print(f"\nDataset rows: {total_rows}")
print(f"Test sequences: {len(X_test)}")
print(f"Input shape: {X_test.shape}")

if len(X_test) != 109:
    raise ValueError(
        f"Expected 109 test sequences, found {len(X_test)}. "
        "Check dataset and split settings."
    )

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# ============================================================
# LOAD FP32 MODEL
# ============================================================

print("\nLoading original FP32 model...")

fp32_model = VolatilityLSTM()

fp32_state = torch.load(
    FP32_PATH,
    map_location="cpu",
    weights_only=True,
)

fp32_model.load_state_dict(fp32_state, strict=True)
fp32_model.eval()

# ============================================================
# LOAD INT8 MODEL
# ============================================================

print("Loading dynamic INT8 TorchScript model...")

int8_model = torch.jit.load(
    str(INT8_PATH),
    map_location="cpu",
)
int8_model.eval()

# ============================================================
# LOAD PACKED DIRECT 4-BIT MODEL
# ============================================================

print("Loading packed direct 4-bit weights...")

fourbit_state = load_packed_model(PACKED_PATH)

fourbit_model = VolatilityLSTM()
fourbit_model.load_state_dict(fourbit_state, strict=True)
fourbit_model.eval()

print("Packed weights reconstructed successfully.")

# ============================================================
# RUN ALL THREE MODELS
# ============================================================

print("\nRunning predictions on identical test sequences...")

with torch.inference_mode():
    fp32_scaled = fp32_model(X_test_tensor).cpu().numpy()
    int8_scaled = int8_model(X_test_tensor).cpu().numpy()
    fourbit_scaled = fourbit_model(X_test_tensor).cpu().numpy()

actual = target_scaler.inverse_transform(y_test)
fp32_predictions = target_scaler.inverse_transform(fp32_scaled)
int8_predictions = target_scaler.inverse_transform(int8_scaled)
fourbit_predictions = target_scaler.inverse_transform(fourbit_scaled)

# ============================================================
# CALCULATE METRICS
# ============================================================

predictions = {
    "FP32": fp32_predictions,
    "INT8": int8_predictions,
    "4bit_Direct": fourbit_predictions,
}

rows = []

for model_name, predicted in predictions.items():
    metrics = calculate_metrics(actual, predicted)

    rows.append({
        "Model": model_name,
        **metrics,
    })

metrics_df = pd.DataFrame(rows)

print("\n" + "=" * 70)
print("FORECASTING PERFORMANCE")
print("=" * 70)

print(metrics_df.to_string(
    index=False,
    float_format=lambda value: f"{value:.10f}",
))

# ============================================================
# COMPARE 4-BIT PREDICTIONS WITH FP32
# ============================================================

scaled_difference = np.abs(fp32_scaled - fourbit_scaled)
real_difference = np.abs(fp32_predictions - fourbit_predictions)

print("\nDIRECT 4-BIT VS FP32 PREDICTION DIFFERENCES")
print("-" * 70)

print(f"Mean scaled difference: {scaled_difference.mean():.12f}")
print(f"Max scaled difference:  {scaled_difference.max():.12f}")
print(f"Mean real difference:   {real_difference.mean():.12f}")
print(f"Max real difference:    {real_difference.max():.12f}")

fp32_rmse = metrics_df.loc[
    metrics_df["Model"] == "FP32", "RMSE"
].iloc[0]

fourbit_rmse = metrics_df.loc[
    metrics_df["Model"] == "4bit_Direct", "RMSE"
].iloc[0]

rmse_change = (
    (fourbit_rmse - fp32_rmse) / fp32_rmse
) * 100

print(f"\n4-bit RMSE change vs FP32: {rmse_change:+.4f}%")

# ============================================================
# SAVE RESULTS
# ============================================================

metrics_df.to_csv(METRICS_PATH, index=False)

predictions_df = pd.DataFrame({
    "Date": pd.to_datetime(test_dates),
    "Actual": actual.reshape(-1),
    "FP32": fp32_predictions.reshape(-1),
    "INT8": int8_predictions.reshape(-1),
    "4bit_Direct": fourbit_predictions.reshape(-1),
})

predictions_df.to_csv(PREDICTIONS_PATH, index=False)

# ============================================================
# STORAGE INFORMATION
# ============================================================

raw_fp32_bytes = sum(
    tensor.numel() * tensor.element_size()
    for tensor in fp32_state.values()
)

packed_bytes = PACKED_PATH.stat().st_size

print("\n" + "=" * 70)
print("STORAGE INFORMATION")
print("=" * 70)

print(f"Raw FP32 state tensors: {raw_fp32_bytes:,} bytes")
print(f"Packed 4-bit file:      {packed_bytes:,} bytes")
print(
    f"Reduction vs raw FP32:  "
    f"{(1 - packed_bytes / raw_fp32_bytes) * 100:.2f}%"
)

print("\nSaved:")
print(METRICS_PATH)
print(PREDICTIONS_PATH)

print("\nVALIDATION COMPLETED SUCCESSFULLY")
print(
    "Note: 4-bit weights are reconstructed to FP32 "
    "before inference; this is not native INT4 execution."
)

