"""
Forecast-bias analysis: is the 2-bit rotation gain about the DIRECTION of
the error (systematic under-prediction) rather than its size?

    python experiments/v2/bias_v2.py

Read-only: uses the forecasts already saved by evaluate_v2.py
(results/forecasts_long.csv.gz and results_pooled/forecasts_long.csv.gz).
No model is retrained, re-quantized or changed.

For every forecast day, the change that quantization causes is
    d_t = ln(Forecast_quantized) - ln(Forecast_FP32)        (same model, same day)
Per run (fold, coin, seed, version):
    Shift          mean of d_t   (< 0: quantization pushes forecasts DOWN)
    Scatter        std of d_t    (random, day-to-day disturbance)
    Bias           mean ln(Forecast / Actual)  (< 0: under-prediction)
    UnderShare     share of days with Forecast < Actual
    Damage         QLIKE change vs FP32 (%)
    Damage_from_down  share of the extra QLIKE that falls on days where
                      quantization lowered the forecast

Outputs in experiments/v2/results_mechanism/:
    bias_summary.csv, bias_tests.csv, bias_link.csv, bias_stress.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config_v2 import BIT_WIDTHS, COINS, FOLDS, ROOT, STRESS_QUANTILE
from data_v2 import fold_dates, load_daily
from stats_v2 import holm, qlike_series

BASE = ROOT / "experiments" / "v2"
OUT = BASE / "results_mechanism"
VARIANTS = {"percoin": "results", "pooled": "results_pooled"}
fmt = lambda v: f"{v:.4g}"


def regimes() -> pd.DataFrame:
    parts = []
    for coin in COINS:
        df = load_daily(coin)
        for fold in FOLDS:
            val_start, _, _ = fold_dates(fold)
            threshold = df.loc[df.Date < val_start, "RV"].quantile(STRESS_QUANTILE)
            part = df[["Date"]].copy()
            part["Fold"], part["Coin"] = fold, coin
            part["Regime"] = np.where(df["RV"] > threshold, "Stress", "Normal")
            parts.append(part)
    return pd.concat(parts)


def per_run(fc: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Join each quantized forecast with the FP32 forecast of the same model and day."""
    keys = ["Fold", "Coin", "Seed", "Date"]
    fp = fc[fc.Method == "FP32"][keys + ["Forecast", "QLIKE_t"]].rename(
        columns={"Forecast": "F_fp", "QLIKE_t": "Q_fp"})
    q = fc[(fc.Seed >= 0) & (fc.Method != "FP32")].merge(fp, on=keys)
    q["d"] = np.log(q["Forecast"]) - np.log(q["F_fp"])
    q["e"] = np.log(q["Forecast"] / q["Actual"])
    q["extra"] = q["QLIKE_t"] - q["Q_fp"]
    q["extra_down"] = np.where(q["d"] < 0, q["extra"], 0.0)

    g = q.groupby(by + ["Method", "Bits"])
    out = g.agg(Shift=("d", "mean"), Scatter=("d", "std"), Bias=("e", "mean"),
                UnderShare=("e", lambda x: float((x < 0).mean())),
                QLIKE=("QLIKE_t", "mean"), QLIKE_fp=("Q_fp", "mean"),
                Extra=("extra", "sum"), Extra_down=("extra_down", "sum")).reset_index()
    out["Damage"] = 100 * (out["QLIKE"] / out["QLIKE_fp"] - 1)
    out["Damage_from_down"] = np.where(out["Extra"] > 0, out["Extra_down"] / out["Extra"], np.nan)
    out["Base"] = out["Method"].str.split("_").str[0]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reg = regimes()
    summaries, tests, links, stress_rows = [], [], [], []

    for variant, res in VARIANTS.items():
        path = BASE / res / "forecasts_long.csv.gz"
        if not path.exists():
            print(f"{variant}: no forecasts found, skipping")
            continue
        fc = pd.read_csv(path, parse_dates=["Date"])
        fc["QLIKE_t"] = qlike_series(fc["Actual"].to_numpy(), fc["Forecast"].to_numpy())
        print(f"{variant}: {len(fc):,} forecasts loaded", flush=True)

        # FP32 reference bias (how the unquantized model already errs)
        fp = fc[fc.Method == "FP32"]
        fp_bias = np.log(fp["Forecast"] / fp["Actual"])
        summaries.append({"Variant": variant, "Bits": 32, "Method": "FP32",
                          "Bias": fp_bias.mean(), "UnderShare": float((fp_bias < 0).mean())})

        runs = per_run(fc, ["Fold", "Coin", "Seed"])
        # Summary per method (mean over runs)
        s = runs.groupby(["Bits", "Method"], sort=False)[
            ["Shift", "Scatter", "Bias", "UnderShare", "Damage", "Damage_from_down"]].mean().reset_index()
        s.insert(0, "Variant", variant)
        summaries += s.to_dict("records")

        # Rotated vs direct on coin-fold units (seeds averaged first)
        unit = runs.groupby(["Fold", "Coin", "Bits", "Base"])[["Shift", "Scatter", "Bias"]].mean()
        block = []
        for bits in BIT_WIDTHS:
            for m in ["FWHT", "RFWHT"]:
                for col in ["Shift", "Scatter", "Bias"]:
                    d = unit.xs((bits, "Direct"), level=("Bits", "Base"))[col]
                    r = unit.xs((bits, m), level=("Bits", "Base"))[col].loc[d.index]
                    block.append({"Variant": variant, "Bits": bits, "Comparison": f"{m} vs Direct",
                                  "Statistic": col, "Direct": d.mean(), "Rotated": r.mean(),
                                  "Wilcoxon_p": stats.wilcoxon(d, r).pvalue})
        adj = holm([b["Wilcoxon_p"] for b in block])
        for b, a in zip(block, adj):
            b["Wilcoxon_p_Holm"] = a
        tests += block

        # Which explains damage: systematic shift or random scatter?
        for bits in BIT_WIDTHS:
            g = runs[runs.Bits == bits].dropna(subset=["Shift", "Scatter", "Damage"])
            for col, label in [("Shift", "Shift (signed)"), ("Scatter", "Scatter")]:
                rho, p = stats.spearmanr(g[col], g["Damage"])
                links.append({"Variant": variant, "Bits": bits, "Predictor": label,
                              "N_runs": len(g), "Spearman_rho": rho, "p": p})
            # Standardized OLS: Damage ~ Shift + Scatter (all methods together)
            X = np.column_stack([np.ones(len(g)),
                                 stats.zscore(g["Shift"]), stats.zscore(g["Scatter"])])
            y = stats.zscore(g["Damage"])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            r2 = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
            links.append({"Variant": variant, "Bits": bits, "Predictor": "OLS: std. beta Shift / Scatter",
                          "N_runs": len(g), "Spearman_rho": np.nan, "p": np.nan,
                          "Beta_Shift": beta[1], "Beta_Scatter": beta[2], "R2": r2})

        # Shift on normal vs stress days
        fcr = fc.merge(reg, on=["Fold", "Coin", "Date"], how="left")
        rr = per_run(fcr, ["Regime", "Fold", "Coin", "Seed"])
        st = rr[rr.Bits == 2].groupby(["Regime", "Method"])[["Shift", "Scatter", "Bias", "UnderShare", "Damage"]].mean()
        st = st.reset_index()
        st.insert(0, "Variant", variant)
        stress_rows += st.to_dict("records")

    if not summaries:
        raise SystemExit("No forecasts found - run evaluate_v2.py first.")

    pd.set_option("display.width", 220)
    for name, rows, title in [
        ("bias_summary.csv", summaries, "Forecast shift, scatter and bias (mean over runs)"),
        ("bias_tests.csv", tests, "Rotated vs direct on coin-fold units (Holm within variant)"),
        ("bias_link.csv", links, "What explains QLIKE damage across runs?"),
        ("bias_stress.csv", stress_rows, "2-bit: normal vs stress days"),
    ]:
        df = pd.DataFrame(rows)
        df.to_csv(OUT / name, index=False)
        print(f"\n=== {title}  ->  {name}")
        shown = df[df.Bits == 2] if name == "bias_tests.csv" else df
        print(shown.to_string(index=False, float_format=fmt))
    print("\n(bias_tests.csv also holds the 4- and 3-bit comparisons)")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
