
from pathlib import Path
import argparse
import pickle
import numpy as np
import pandas as pd
import torch

from activation_quantizer import lstm_forward
from quantizer_multibit import load_model

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/walk_forward"

torch.set_num_threads(1)

FOLDS = {
    "Fold_1": (480, 540),
    "Fold_2": (540, 600),
    "Fold_3": (600, 660)
}


def evaluate(fold, asset, seed):

    start, end = FOLDS[fold]

    folder = BASE / "outputs" / fold / asset / f"seed_{seed}"

    output = folder / "w4a4_evaluation"

    if output.exists():
        raise FileExistsError(output)

    with open(folder / "models/lstm_scaler.pkl", "rb") as f:
        scalers = pickle.load(f)

    filename = asset.lower().replace("-", "_") + "_processed.csv"

    df = pd.read_csv(
        ROOT / "data" / filename,
        parse_dates=["Date"]
    ).sort_values("Date").reset_index(drop=True)

    features = scalers["feature_scaler"].transform(
        df[scalers["feature_columns"]].to_numpy(
            dtype=np.float64
        )
    )

    inputs = torch.from_numpy(
        np.asarray([
            features[i-14:i]
            for i in range(start, end)
        ], dtype=np.float32)
    )

    actual = df["Volatility_7D"].iloc[start:end].to_numpy()

    persistence = df["Volatility_7D"].iloc[
        start-1:end-1
    ].to_numpy()

    dates = pd.to_datetime(
        df["Date"].iloc[start:end], utc=True
    ).reset_index(drop=True)

    saved = pd.read_csv(
        folder / "multibit_evaluation/multibit_predictions.csv"
    )

    assert len(saved) == len(actual) == 60

    assert dates.equals(
        pd.to_datetime(saved["Date"], utc=True)
    )

    np.testing.assert_allclose(
        actual, saved["Actual_Volatility"],
        rtol=1e-6, atol=1e-8
    )

    np.testing.assert_allclose(
        persistence, saved["Persistence"],
        rtol=1e-6, atol=1e-8
    )

    fp32_path = folder / "models/lstm_baseline.pth"

    direct_path = (
        folder / "multibit_evaluation/Direct_4bit.bin"
    )

    fwht_path = (
        folder / "multibit_evaluation/FWHT_4bit.bin"
    )

    fp32 = torch.load(
        fp32_path,
        map_location="cpu",
        weights_only=True
    )

    direct = load_model(direct_path)
    fwht = load_model(fwht_path)

    configurations = [
        ("FP32", fp32, None, 32, fp32_path),
        ("W32A4", fp32, 4, 32, fp32_path),
        ("Direct_W4A32", direct, None, 4, direct_path),
        ("FWHT_W4A32", fwht, None, 4, fwht_path),
        ("Direct_W4A4", direct, 4, 4, direct_path),
        ("FWHT_W4A4", fwht, 4, 4, fwht_path)
    ]

    rows = []

    predictions = pd.DataFrame({
        "Date": dates,
        "Actual_Volatility": actual,
        "Persistence": persistence
    })

    with torch.inference_mode():

        for name, state, bits, weight_bits, model_path in configurations:

            scaled = lstm_forward(
                state, inputs,
                activation_bits=bits
            ).numpy()

            predicted = scalers[
                "target_scaler"
            ].inverse_transform(scaled).reshape(-1)

            assert np.isfinite(predicted).all()

            predictions[name] = predicted

            residual = actual - predicted

            size = model_path.stat().st_size

            rows.append({
                "Fold": fold,
                "Asset": asset,
                "Seed": seed,
                "Method": name,
                "Weight_Bits": weight_bits,
                "Activation_Bits": 32 if bits is None else bits,
                "RMSE": np.sqrt(np.mean(residual**2)),
                "MAE": np.mean(np.abs(residual)),
                "Storage_Bytes": size,
                "Compression_Ratio":
                    fp32_path.stat().st_size / size,
                "Test_Observations": len(actual)
            })

    for name, reference in [
        ("FP32", "FP32"),
        ("Direct_W4A32", "Direct_4bit"),
        ("FWHT_W4A32", "FWHT_4bit")
    ]:
        np.testing.assert_allclose(
            predictions[name],
            saved[reference],
            rtol=1e-5, atol=1e-7
        )

    results = pd.DataFrame(rows)

    baseline = results.loc[
        results["Method"] == "FP32", "RMSE"
    ].iloc[0]

    results["RMSE_Change_Percent"] = (
        results["RMSE"] / baseline - 1
    ) * 100

    output.mkdir(parents=True, exist_ok=False)

    results.to_csv(
        output / "w4a4_results.csv",
        index=False
    )

    predictions.to_csv(
        output / "w4a4_predictions.csv",
        index=False
    )

    print(f"Asset: {asset} | Fold: {fold} | Seed: {seed}")
    print("Date and target alignment: PASSED")
    print("Weight-only reproduction: PASSED")

    print(results[[
        "Method", "RMSE", "MAE",
        "RMSE_Change_Percent"
    ]].to_string(
        index=False,
        float_format="%.8f"
    ))

    print("EVALUATION COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--fold", choices=FOLDS, required=True)
    parser.add_argument("--coin", required=True)
    parser.add_argument("--seed", type=int, required=True)

    args = parser.parse_args()

    evaluate(args.fold, args.coin, args.seed)
