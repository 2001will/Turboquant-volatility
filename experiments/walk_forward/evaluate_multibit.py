
from pathlib import Path
import argparse
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import quantizer_multibit as mb

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/walk_forward"

torch.set_num_threads(1)

FOLDS = {
    "Fold_1": (420, 480, 540),
    "Fold_2": (480, 540, 600),
    "Fold_3": (540, 600, 660)
}

ASSETS = [
    "BTC-USD", "ETH-USD", "SOL-USD",
    "XRP-USD", "DOGE-USD"
]

SEQUENCE_LENGTH = 14


class VolatilityLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )

        self.output_layer = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.output_layer(output[:, -1, :])


def predict(state, inputs, scaler):
    model = VolatilityLSTM()
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.inference_mode():
        scaled = model(inputs).numpy()

    predictions = scaler.inverse_transform(
        scaled
    ).reshape(-1)

    assert np.isfinite(predictions).all()

    return predictions


def metrics(actual, predicted):
    residual = actual - predicted

    return {
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "MAE": float(np.mean(np.abs(residual)))
    }


def evaluate(fold, asset, seed):
    train_end, validation_end, test_end = FOLDS[fold]

    folder = (
        BASE / "outputs" / fold / asset / f"seed_{seed}"
    )

    output = folder / "multibit_evaluation"

    if output.exists():
        raise FileExistsError(output)

    model_path = folder / "models/lstm_baseline.pth"

    with open(folder / "models/lstm_scaler.pkl", "rb") as f:
        scalers = pickle.load(f)

    data_path = (
        ROOT / "data"
        / f"{asset.lower().replace('-', '_')}_processed.csv"
    )

    df = pd.read_csv(
        data_path, parse_dates=["Date"]
    ).sort_values("Date").reset_index(drop=True)

    features = scalers["feature_scaler"].transform(
        df[scalers["feature_columns"]].to_numpy(
            dtype=np.float64
        )
    )

    inputs = torch.from_numpy(np.asarray([
        features[i-SEQUENCE_LENGTH:i]
        for i in range(validation_end, test_end)
    ], dtype=np.float32))

    actual = df["Volatility_7D"].iloc[
        validation_end:test_end
    ].to_numpy()

    persistence = df["Volatility_7D"].iloc[
        validation_end-1:test_end-1
    ].to_numpy()

    dates = pd.to_datetime(
        df["Date"].iloc[validation_end:test_end],
        utc=True
    ).reset_index(drop=True)

    saved = pd.read_csv(
        folder / "results/lstm_predictions.csv"
    )

    assert len(actual) == len(saved) == 60

    assert dates.equals(
        pd.to_datetime(saved["Date"], utc=True)
    )

    np.testing.assert_allclose(
        actual,
        saved["Actual_Volatility"],
        rtol=1e-6,
        atol=1e-8
    )

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    fp32 = predict(
        state, inputs, scalers["target_scaler"]
    )

    np.testing.assert_allclose(
        fp32,
        saved["Predicted_Volatility"],
        rtol=1e-5,
        atol=1e-7
    )

    fp32_metrics = metrics(actual, fp32)
    fp32_bytes = model_path.stat().st_size

    persistence_rmse = metrics(
        actual, persistence
    )["RMSE"]

    output.mkdir(parents=True, exist_ok=False)

    rows = []

    predictions = pd.DataFrame({
        "Date": dates,
        "Actual_Volatility": actual,
        "Persistence": persistence,
        "FP32": fp32
    })

    def record(method, bits, predicted, size, mse):
        scores = metrics(actual, predicted)

        rows.append({
            "Fold": fold,
            "Asset": asset,
            "Seed": seed,
            "Method": method,
            "Weight_Bits": bits,
            "Activation_Bits": 32,
            **scores,
            "FP32_RMSE": fp32_metrics["RMSE"],
            "RMSE_Change_Percent": (
                scores["RMSE"] / fp32_metrics["RMSE"] - 1
            ) * 100,
            "Persistence_RMSE": persistence_rmse,
            "Improvement_vs_Persistence_Percent": (
                1 - scores["RMSE"] / persistence_rmse
            ) * 100,
            "Storage_Bytes": size,
            "Compression_Ratio": fp32_bytes / size,
            "Storage_Reduction_Percent": (
                1 - size / fp32_bytes
            ) * 100,
            "Weight_MSE": mse,
            "Test_Observations": len(actual)
        })

    record("FP32", 32, fp32, fp32_bytes, 0.0)

    for method in ("Direct", "FWHT"):
        for bits in (4, 3, 2):

            label = f"{method}_{bits}bit"
            packed_path = output / f"{label}.bin"

            mb.export_model(
                state, packed_path, bits, method
            )

            restored = mb.load_model(packed_path)

            assert set(state) == set(restored)

            squared_error = 0.0
            count = 0

            for name, original in state.items():
                reconstructed = restored[name]

                assert original.shape == reconstructed.shape
                assert torch.isfinite(reconstructed).all()

                if original.ndim < 2:
                    assert torch.equal(
                        original, reconstructed
                    )
                else:
                    squared_error += (
                        (original - reconstructed)**2
                    ).sum().item()

                    count += original.numel()

            predicted = predict(
                restored,
                inputs,
                scalers["target_scaler"]
            )

            predictions[label] = predicted

            record(
                label,
                bits,
                predicted,
                packed_path.stat().st_size,
                squared_error / count
            )

    results = pd.DataFrame(rows)

    results.to_csv(
        output / "multibit_results.csv",
        index=False
    )

    predictions.to_csv(
        output / "multibit_predictions.csv",
        index=False
    )

    print(f"Asset: {asset} | Fold: {fold} | Seed: {seed}")
    print("FP32 reproduction: PASSED")
    print("Date and target alignment: PASSED")

    print(results[[
        "Method",
        "RMSE",
        "MAE",
        "RMSE_Change_Percent",
        "Storage_Bytes",
        "Compression_Ratio"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}"
    ))

    print("Saved:", output)
    print("EVALUATION COMPLETED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold", choices=FOLDS, required=True
    )

    parser.add_argument(
        "--coin", choices=ASSETS, required=True
    )

    parser.add_argument(
        "--seed", type=int, required=True
    )

    args = parser.parse_args()

    evaluate(args.fold, args.coin, args.seed)
