from pathlib import Path
import sys
import pickle

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import lstm_baseline as baseline
import export_turboquant_4bit_direct as direct
import export_turboquant_4bit as fwht

import json

SEEDS = json.loads(
    (
        ROOT
        / "experiments"
        / "multi_seed"
        / "multicoin_seeds.json"
    ).read_text()
)
BASE = ROOT / "experiments" / "multi_seed"
OUTPUTS = BASE / "outputs_multicoin" / "ETH-USD"

torch.set_num_threads(1)

# Reproduce the original chronological test split.
df = pd.read_csv(ROOT / "data" / "eth_usd_processed.csv", parse_dates=["Date"])

raw_features = df[baseline.FEATURE_COLUMNS].to_numpy(
    dtype=np.float64
)
raw_targets = df[[baseline.TARGET_COLUMN]].to_numpy(
    dtype=np.float64
)
dates = df["Date"].to_numpy()

train_end = int(len(df) * baseline.TRAIN_RATIO)
validation_end = int(
    len(df) * (
        baseline.TRAIN_RATIO + baseline.VALIDATION_RATIO
    )
)
test_start = validation_end - baseline.SEQUENCE_LENGTH

def build_model(state):
    model = baseline.VolatilityLSTM(
        input_size=len(baseline.FEATURE_COLUMNS),
        hidden_size=baseline.HIDDEN_SIZE,
        num_layers=baseline.NUM_LAYERS,
        dropout=baseline.DROPOUT,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

rows = []

for seed in SEEDS:
    folder = OUTPUTS / f"seed_{seed}"

    with open(folder / "models/lstm_scaler.pkl", "rb") as f:
        saved_scalers = pickle.load(f)

    if isinstance(saved_scalers, dict):
        feature_scaler = saved_scalers["feature_scaler"]
        target_scaler = saved_scalers["target_scaler"]
    else:
        feature_scaler, target_scaler = saved_scalers

    scaled_features = feature_scaler.transform(raw_features)
    scaled_targets = target_scaler.transform(raw_targets)

    X, _, _ = baseline.create_sequences(
        scaled_features,
        scaled_targets,
        dates,
        baseline.SEQUENCE_LENGTH,
    )

    # Correct next-day alignment:
    # The final input is row t; the target stored at row t
    # represents volatility at t+1.
    y = scaled_targets[
        baseline.SEQUENCE_LENGTH - 1:-1
    ]

    assert len(X) == len(y), "Sequence/target length mismatch"

    X_test = torch.tensor(
        X[test_start:],
        dtype=torch.float32,
    )
    y_test = y[test_start:]

    assert len(X_test) == 109, "Unexpected test set size"

    actual = target_scaler.inverse_transform(y_test)

    model_files = {
        "FP32": folder / "models/lstm_baseline.pth",
        "Direct_4bit": (
            folder / "compressed/lstm_4bit_direct_packed.bin"
        ),
        "FWHT_4bit": (
            folder / "compressed/lstm_4bit_fwht_packed.bin"
        ),
    }

    for method, path in model_files.items():
        if method == "FP32":
            state = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
        elif method == "Direct_4bit":
            state = direct.load_direct_model(path)
        else:
            state = fwht.load_packed_model(path)

        model = build_model(state)

        predicted_scaled = baseline.predict(
            model,
            X_test,
            torch.device("cpu"),
        )

        predicted = target_scaler.inverse_transform(
            predicted_scaled
        )

        metrics = baseline.calculate_metrics(
            actual,
            predicted,
        )

        rows.append({
            "Seed": seed,
            "Method": method,
            "Model_Size_Bytes": path.stat().st_size,
            **metrics,
        })

        print(
            f"Seed {seed:<5} | {method:<12} | "
            f"RMSE={metrics['RMSE']:.8f} | "
            f"MAE={metrics['MAE']:.8f} | "
            f"R2={metrics['R2']:.6f}"
        )

results = pd.DataFrame(rows)

# Verify FP32 values against the saved training results.
for seed in SEEDS:
    original = pd.read_csv(
        OUTPUTS / f"seed_{seed}/results/lstm_results.csv"
    ).iloc[0]

    evaluated = results[
        (results["Seed"] == seed)
        & (results["Method"] == "FP32")
    ].iloc[0]

    for metric in ["RMSE", "MAE", "R2"]:
        assert np.isclose(
            original[metric],
            evaluated[metric],
            rtol=1e-4,
            atol=1e-8,
        ), f"FP32 mismatch: seed={seed}, metric={metric}"

BASE.mkdir(parents=True, exist_ok=True)
output_path = BASE / "ethereum_accuracy_results_20seeds.csv"
results.to_csv(output_path, index=False)

print("\nFP32 reproducibility verification: PASSED")
print(f"Saved results to: {output_path}")
