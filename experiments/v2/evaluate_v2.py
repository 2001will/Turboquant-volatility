"""
Step 4 - Quantize every trained model and evaluate all forecasts.

    python experiments/v2/evaluate_v2.py

For each coin / fold / seed it evaluates:
    FP32, and {Direct, FWHT, RFWHT} x {4, 3, 2}-bit weights
plus the classical baselines (Persistence, HAR) once per coin / fold.

Outputs (experiments/v2/results/):
    run_metrics.csv        - one row per model version (RMSE, MAE, QLIKE, bytes)
    forecasts_long.csv.gz  - every single forecast (for DM tests / stress analysis)
Quantized model files are also written next to each model
(outputs/.../seed_<s>/quantized/*.tqv2) for the Raspberry Pi benchmark.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

import quantizer_v2 as qz
from config_v2 import BIT_WIDTHS, COINS, FOLDS, METHODS, RESULTS_V2, SEEDS
from data_v2 import Standardizer, har_forecast, make_fold_data, persistence_forecast
from stats_v2 import all_metrics
from train_v2 import VolatilityLSTM, is_done, run_dir

torch.set_num_threads(1)


def predict_rv(state_np: dict, X: np.ndarray, y_scaler: Standardizer, smear: float) -> np.ndarray:
    model = VolatilityLSTM()
    model.load_state_dict({k: torch.tensor(v) for k, v in state_np.items()}, strict=True)
    model.eval()
    with torch.inference_mode():
        scaled = model(torch.tensor(X, dtype=torch.float32)).numpy()
    forecast = np.exp(y_scaler.inverse(scaled).reshape(-1)) * smear
    if not np.all(np.isfinite(forecast)):
        raise ValueError("non-finite forecast")
    return forecast


def main() -> None:
    RESULTS_V2.mkdir(parents=True, exist_ok=True)
    metric_rows, forecast_frames = [], []

    def record(fold, coin, seed, method, bits, dates, actual, forecast, sizes=None):
        row = {"Fold": fold, "Coin": coin, "Seed": seed, "Method": method, "Bits": bits,
               **all_metrics(actual, forecast)}
        if sizes:
            row.update({"Storage_Bytes": sizes["total"], "Code_Bytes": sizes.get("codes", 0),
                        "Scale_Bytes": sizes.get("scales", 0),
                        "FP32_Tensor_Bytes": sizes.get("fp32", 0),
                        "Header_Bytes": sizes.get("header", 0)})
        metric_rows.append(row)
        forecast_frames.append(pd.DataFrame({
            "Fold": fold, "Coin": coin, "Seed": seed, "Method": method, "Bits": bits,
            "Date": dates, "Actual": actual, "Forecast": forecast}))

    for fold in FOLDS:
        for coin in COINS:
            seeds = [s for s in SEEDS if is_done(fold, coin, s)]
            if not seeds:
                print(f"{fold} {coin}: no trained models, skipping")
                continue
            fd = make_fold_data(coin, fold)
            dates, actual = fd["test_origin_dates"], fd["test_actual_rv"]

            record(fold, coin, -1, "Persistence", 32, dates, actual, persistence_forecast(fd))
            record(fold, coin, -1, "HAR", 32, dates, actual, har_forecast(fd))

            for seed in seeds:
                folder = run_dir(fold, coin, seed)
                meta = json.loads((folder / "meta.json").read_text())
                y_scaler = Standardizer.from_dict(meta["y_scaler"])
                state = {k: v.numpy() for k, v in
                         torch.load(folder / "model.pth", map_location="cpu").items()}

                fp32_sizes = {"total": qz.fp32_size(state)}
                record(fold, coin, seed, "FP32", 32, dates, actual,
                       predict_rv(state, fd["X_test"], y_scaler, meta["smear"]), fp32_sizes)

                for bits in BIT_WIDTHS:
                    for method in METHODS:
                        blob, sizes = qz.quantize_state(state, bits, method, seed=seed)
                        qz.save(blob, folder / "quantized" / f"{method}_W{bits}.tqv2")
                        restored = qz.dequantize(blob)
                        forecast = predict_rv(restored, fd["X_test"], y_scaler, meta["smear"])
                        record(fold, coin, seed, f"{method}_W{bits}", bits,
                               dates, actual, forecast, sizes)
            print(f"{fold} {coin}: evaluated {len(seeds)} seeds", flush=True)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RESULTS_V2 / "run_metrics.csv", index=False)
    pd.concat(forecast_frames).to_csv(RESULTS_V2 / "forecasts_long.csv.gz", index=False)
    print(f"\nSaved {len(metrics)} rows to {RESULTS_V2 / 'run_metrics.csv'}")
    print("Next: python experiments/v2/analyze_v2.py")


if __name__ == "__main__":
    main()
