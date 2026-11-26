"""
Recalibration check: can a cheap bias correction replace rotation?

    python experiments/v2/recalib_v2.py

A reviewer may ask: "Direct 2-bit models are biased - why not just
re-estimate their scale on validation data instead of rotating?"
This script answers that. Nothing is retrained; the saved test forecasts
are rescaled by one constant per model, estimated on the VALIDATION
period only (no test data is used for calibration).

Calibrations compared (each applied to every version, FP32 included):
  None      forecasts as evaluated (FP32 smearing factor for all versions)
  Smear     each quantized model gets its own smearing factor,
            mean(exp(validation log residual)), the same rule FP32 uses
  QLIKEopt  the constant scale c that minimizes QLIKE on validation:
            c^2 = mean(RV_val^2 / F_val^2)   (closed form)

Damage is measured against FP32 under the SAME calibration.

Outputs in experiments/v2/results_mechanism/:
    recal_factors.csv  one row per model version (the estimated scales)
    recal_summary.csv  QLIKE damage per method, all / normal / stress days
    recal_tests.csv    rotated vs direct under each calibration (Wilcoxon, Holm)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

import quantizer_v2 as qz
from bias_v2 import regimes
from config_v2 import BIT_WIDTHS, COINS, FOLDS, METHODS, ROOT, SEEDS
from data_v2 import Standardizer, make_fold_data
from stats_v2 import holm, paired_comparison, qlike_series
from train_v2 import VolatilityLSTM

torch.set_num_threads(1)
BASE = ROOT / "experiments" / "v2"
OUT = BASE / "results_mechanism"
VARIANTS = {"percoin": ("outputs", "results"), "pooled": ("outputs_pooled", "results_pooled")}
VERSIONS = [("FP32", None)] + [(f"{m}_W{b}", (m, b)) for b in BIT_WIDTHS for m in METHODS]
CALIBRATIONS = ["None", "Smear", "QLIKEopt"]
fmt = lambda v: f"{v:.4g}"


def predict_log(state_np: dict, X: np.ndarray, y_scaler: Standardizer) -> np.ndarray:
    model = VolatilityLSTM()
    model.load_state_dict({k: torch.tensor(v) for k, v in state_np.items()}, strict=True)
    model.eval()
    with torch.inference_mode():
        scaled = model(torch.tensor(X, dtype=torch.float32)).numpy()
    return y_scaler.inverse(scaled).reshape(-1)          # predicted log RV


def factors_for_variant(out_dir: str) -> pd.DataFrame:
    rows, done = [], 0
    cache = {}
    for fold in FOLDS:
        for coin in COINS:
            if (coin, fold) not in cache:
                cache[(coin, fold)] = make_fold_data(coin, fold)
            fd = cache[(coin, fold)]
            for seed in SEEDS:
                folder = BASE / out_dir / fold / coin / f"seed_{seed}"
                if not (folder / "model.pth").exists():
                    continue
                meta = json.loads((folder / "meta.json").read_text())
                y_s = Standardizer.from_dict(meta["y_scaler"])
                s_fp = meta["smear"]
                state = {k: v.numpy() for k, v in
                         torch.load(folder / "model.pth", map_location="cpu").items()}
                log_actual = y_s.inverse(fd["y_val"]).reshape(-1)
                rv_val = np.exp(log_actual)
                for name, spec in VERSIONS:
                    if spec is None:
                        st = state
                    else:
                        blob, _ = qz.quantize_state(state, spec[1], spec[0], seed=seed)
                        st = qz.dequantize(blob)
                    log_pred = predict_log(st, fd["X_val"], y_s)
                    smear_q = float(np.mean(np.exp(log_actual - log_pred)))
                    c_q = float(np.sqrt(np.mean(rv_val ** 2 / np.exp(log_pred) ** 2)))
                    rows.append({"Fold": fold, "Coin": coin, "Seed": seed, "Method": name,
                                 "Smear_FP32": s_fp, "Smear_q": smear_q, "QLIKEopt_c": c_q,
                                 # multiply the saved forecast (which used s_fp) by these:
                                 "Factor_Smear": smear_q / s_fp, "Factor_QLIKEopt": c_q / s_fp})
                done += 1
                if done % 20 == 0:
                    print(f"  {out_dir}: {done} models calibrated", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reg = regimes()
    all_factors, summaries, tests = [], [], []

    for variant, (out_dir, res_dir) in VARIANTS.items():
        path = BASE / res_dir / "forecasts_long.csv.gz"
        if not path.exists():
            print(f"{variant}: no forecasts found, skipping")
            continue
        print(f"{variant}: estimating validation scales...", flush=True)
        fac = factors_for_variant(out_dir)
        fac.insert(0, "Variant", variant)
        all_factors.append(fac)

        # Sanity check: re-estimated FP32 smearing must equal the stored one.
        fp = fac[fac.Method == "FP32"]
        gap = float(np.max(np.abs(fp["Smear_q"] - fp["Smear_FP32"])))
        print(f"  check: FP32 smearing reproduced (max difference {gap:.1e})")
        if gap > 1e-3:
            raise SystemExit("FP32 smearing factor not reproduced - stopping.")

        fc = pd.read_csv(path, parse_dates=["Date"])
        fc = fc[fc.Seed >= 0].merge(fac[["Fold", "Coin", "Seed", "Method",
                                         "Factor_Smear", "Factor_QLIKEopt"]],
                                    on=["Fold", "Coin", "Seed", "Method"])
        fc = fc.merge(reg, on=["Fold", "Coin", "Date"], how="left")
        fc["Factor_None"] = 1.0

        for cal in CALIBRATIONS:
            q = qlike_series(fc["Actual"].to_numpy(), (fc["Forecast"] * fc[f"Factor_{cal}"]).to_numpy())
            d = fc.assign(Q=q)
            for scope, sub in [("All days", d), ("Normal", d[d.Regime == "Normal"]),
                               ("Stress", d[d.Regime == "Stress"])]:
                # unit = coin-fold; seeds averaged within the unit
                unit = (sub.groupby(["Fold", "Coin", "Seed", "Method"])["Q"].mean()
                           .groupby(["Fold", "Coin", "Method"]).mean().unstack("Method"))
                for name, _ in VERSIONS:
                    summaries.append({"Variant": variant, "Calibration": cal, "Days": scope,
                                      "Method": name, "Mean_QLIKE": unit[name].mean(),
                                      "Damage_vs_FP32_%": 100 * (unit[name] / unit["FP32"] - 1).mean()})
                block = []
                for bits in BIT_WIDTHS:
                    for m in ["FWHT", "RFWHT"]:
                        res = paired_comparison(unit[f"Direct_W{bits}"], unit[f"{m}_W{bits}"])
                        block.append({"Variant": variant, "Calibration": cal, "Days": scope,
                                      "Bits": bits, "Comparison": f"{m} vs Direct", **res})
                adj = holm([b["Wilcoxon_p"] for b in block])
                for b, a in zip(block, adj):
                    b["Wilcoxon_p_Holm"] = a
                tests += block

    if not all_factors:
        raise SystemExit("No forecasts found - run evaluate_v2.py first.")
    pd.concat(all_factors).to_csv(OUT / "recal_factors.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "recal_summary.csv", index=False)
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "recal_tests.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== 2-bit QLIKE damage vs FP32 under each calibration  ->  recal_summary.csv")
    two = summary[summary.Method.str.endswith("_W2")].pivot_table(
        index=["Variant", "Days", "Method"], columns="Calibration", values="Damage_vs_FP32_%")
    print(two[CALIBRATIONS].to_string(float_format=fmt))

    print("\n=== Rotated vs direct under each calibration, all days  ->  recal_tests.csv")
    cols = ["Variant", "Calibration", "Bits", "Comparison", "Improvement_Percent",
            "Wins", "Losses", "Wilcoxon_p_Holm"]
    print(tests[tests.Days == "All days"][cols].to_string(index=False, float_format=fmt))

    print("\n=== Same, stress days only")
    print(tests[(tests.Days == "Stress") & (tests.Bits == 2)][cols].to_string(index=False, float_format=fmt))

    # The reviewer's exact question: recalibrated Direct vs un-recalibrated RFWHT
    print("\n=== Reviewer's question: mean QLIKE (lower = better), all days, vs original FP32")
    s = summary[(summary.Days == "All days")]
    for variant in s.Variant.unique():
        v = s[s.Variant == variant].set_index(["Calibration", "Method"])["Mean_QLIKE"]
        base = v[("None", "FP32")]
        show = [("FP32 (as evaluated)", ("None", "FP32")),
                ("Direct_W2, no recal", ("None", "Direct_W2")),
                ("Direct_W2 + Smear", ("Smear", "Direct_W2")),
                ("Direct_W2 + QLIKEopt", ("QLIKEopt", "Direct_W2")),
                ("RFWHT_W2, no recal", ("None", "RFWHT_W2")),
                ("RFWHT_W2 + QLIKEopt", ("QLIKEopt", "RFWHT_W2"))]
        print(f"{variant}:")
        for label, key in show:
            print(f"   {label:22s} QLIKE {v[key]:.4f}  ({100 * (v[key] / base - 1):+.1f}% vs FP32)")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
