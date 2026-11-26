
from pathlib import Path
import pickle
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "btc_processed.csv"
SCALER_PATH = ROOT / "models" / "lstm_scaler.pkl"
OUTPUT_DIR = ROOT / "edge_models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 14
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

print("=" * 65)
print("PREPARING SHARED EDGE TEST DATA")
print("=" * 65)

with open(SCALER_PATH, "rb") as f:
    scaler_data = pickle.load(f)

feature_scaler = scaler_data["feature_scaler"]
target_scaler = scaler_data["target_scaler"]
feature_columns = scaler_data["feature_columns"]
target_column = scaler_data["target_column"]

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

features = feature_scaler.transform(
    df[feature_columns].to_numpy(dtype=np.float64)
)

targets = target_scaler.transform(
    df[[target_column]].to_numpy(dtype=np.float64)
)

X, y, dates = [], [], []

for end_index in range(SEQUENCE_LENGTH, len(df)):
    X.append(features[end_index-SEQUENCE_LENGTH:end_index])
    y.append(targets[end_index])
    dates.append(df["Date"].iloc[end_index])

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

validation_end = int(
    len(df) * (TRAIN_RATIO + VALIDATION_RATIO)
)

test_start = validation_end - SEQUENCE_LENGTH

X_test = X[test_start:]
y_test = y[test_start:]
test_dates = np.asarray(dates)[test_start:]

assert X_test.shape == (109, 14, 5), X_test.shape
assert y_test.shape == (109, 1), y_test.shape

# Save portable NumPy files.
np.save(OUTPUT_DIR / "lstm_test_inputs.npy", X_test)
np.save(OUTPUT_DIR / "lstm_test_targets_scaled.npy", y_test)

# Save original-scale targets for accuracy checks.
actual = target_scaler.inverse_transform(y_test)
np.save(OUTPUT_DIR / "lstm_test_targets_real.npy", actual)

# Save corresponding dates.
pd.DataFrame({
    "Date": pd.to_datetime(test_dates)
}).to_csv(
    OUTPUT_DIR / "lstm_test_dates.csv",
    index=False
)

input_path = OUTPUT_DIR / "lstm_test_inputs.npy"

sha256 = hashlib.sha256(
    input_path.read_bytes()
).hexdigest()

print(f"Dataset rows: {len(df)}")
print(f"Test input shape: {X_test.shape}")
print(f"Target shape: {y_test.shape}")
print(f"Input dtype: {X_test.dtype}")
print(f"Input SHA256: {sha256}")

print("\nFiles saved:")
for name in [
    "lstm_test_inputs.npy",
    "lstm_test_targets_scaled.npy",
    "lstm_test_targets_real.npy",
    "lstm_test_dates.csv",
]:
    path = OUTPUT_DIR / name
    print(f"  {name}: {path.stat().st_size:,} bytes")

print("\nSHARED EDGE TEST DATA PREPARED SUCCESSFULLY")

