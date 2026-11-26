"""
Step 5 - Statistics, tables and a figure from the evaluation results.

    python experiments/v2/analyze_v2.py

Writes CSV tables + one figure to experiments/v2/results/ and prints
a short summary in the terminal.

Unit of analysis: one coin-fold combination (5 coins x 4 folds = 20
units). Seed results are averaged within a unit first, so the 20 seeds
are NOT treated as independent samples (same approach as your v1).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config_v2 import BIT_WIDTHS, COINS, FOLDS, RESULTS_V2, STRESS_QUANTILE
from data_v2 import fold_dates, load_daily
from stats_v2 import diebold_mariano, holm, paired_comparison, qlike_series

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
R = RESULTS_V2


def save(df: pd.DataFrame, name: str, title: str) -> None:
    df.to_csv(R / name, index=False)
    print(f"\n=== {title}  ->  {name}")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.5g}"))


def main() -> None:
    runs = pd.read_csv(R / "run_metrics.csv")
    fc = pd.read_csv(R / "forecasts_long.csv.gz", parse_dates=["Date"])
    fc["QLIKE_t"] = qlike_series(fc["Actual"].to_numpy(), fc["Forecast"].to_numpy())

    # ---------- unit-level (seed-averaged) metrics -----------------------
    unit = (runs.groupby(["Fold", "Coin", "Method"], as_index=False)
                [["QLIKE", "RMSE", "MAE"]].mean())
    wide = {m: unit.pivot_table(index=["Fold", "Coin"], columns="Method", values=m)
            for m in ["QLIKE", "RMSE", "MAE"]}

    # ---------- Table 1: overall accuracy and storage --------------------
    fp32_bytes = runs.loc[runs.Method == "FP32", "Storage_Bytes"].mean()
    rows = []
    for method in wide["QLIKE"].columns:
        q, r = wide["QLIKE"][method], wide["RMSE"][method]
        row = {"Method": method,
               "Mean_QLIKE": q.mean(), "Mean_RMSE": r.mean(),
               "Mean_MAE": wide["MAE"][method].mean(),
               "QLIKE_vs_FP32_%": 100 * (q / wide["QLIKE"]["FP32"] - 1).mean(),
               "RMSE_vs_FP32_%": 100 * (r / wide["RMSE"]["FP32"] - 1).mean()}
        stored = runs.loc[runs.Method == method, "Storage_Bytes"]
        if stored.notna().any():
            row["Storage_Bytes"] = stored.mean()
            row["Compression_x"] = fp32_bytes / stored.mean()
        rows.append(row)
    order = ["Persistence", "HAR", "FP32"] + [f"{m}_W{b}" for b in BIT_WIDTHS
                                              for m in ("Direct", "FWHT", "RFWHT")]
    t1 = pd.DataFrame(rows).set_index("Method").reindex(order).reset_index()
    save(t1, "table1_accuracy_storage.csv", "Table 1. Accuracy and storage (mean over 20 coin-fold units)")

    # ---------- Table 2: is the LSTM better than the baselines? ----------
    ens = (fc[fc.Method == "FP32"].groupby(["Fold", "Coin", "Date"], as_index=False)
           .agg(Actual=("Actual", "first"), Forecast=("Forecast", "mean")))
    ens["QLIKE_t"] = qlike_series(ens["Actual"].to_numpy(), ens["Forecast"].to_numpy())
    rows = []
    for (fold, coin), g in ens.groupby(["Fold", "Coin"]):
        g = g.sort_values("Date")
        row = {"Fold": fold, "Coin": coin, "LSTM_FP32_QLIKE": g["QLIKE_t"].mean()}
        for base in ["HAR", "Persistence"]:
            b = fc[(fc.Method == base) & (fc.Fold == fold) & (fc.Coin == coin)].sort_values("Date")
            stat, p = diebold_mariano(g["QLIKE_t"].to_numpy(), b["QLIKE_t"].to_numpy())
            row[f"{base}_QLIKE"] = b["QLIKE_t"].mean()
            row[f"DM_vs_{base}"] = stat
            row[f"p_vs_{base}"] = p
        seeds = runs[(runs.Method == "FP32") & (runs.Fold == fold) & (runs.Coin == coin)]
        row["Seeds_beating_HAR_%"] = 100 * (seeds["QLIKE"] < row["HAR_QLIKE"]).mean()
        rows.append(row)
    t2 = pd.DataFrame(rows)
    save(t2, "table2_lstm_vs_baselines.csv",
         "Table 2. FP32 LSTM (seed-averaged forecast) vs HAR and Persistence; DM < 0 = LSTM better")

    # ---------- Table 3: FWHT / RFWHT vs Direct (paired, Holm) -----------
    rows = []
    for metric in ["QLIKE", "RMSE"]:
        block = []
        for bits in BIT_WIDTHS:
            for variant in ["FWHT", "RFWHT"]:
                res = paired_comparison(wide[metric][f"Direct_W{bits}"],
                                        wide[metric][f"{variant}_W{bits}"])
                block.append({"Metric": metric, "Bits": bits,
                              "Comparison": f"{variant} vs Direct", **res})
        adj = holm([b["Wilcoxon_p"] for b in block])
        for b, a in zip(block, adj):
            b["Wilcoxon_p_Holm"] = a
        rows += block
    t3 = pd.DataFrame(rows)
    save(t3, "table3_rotation_vs_direct.csv",
         "Table 3. Rotation vs direct quantization (improvement > 0 = rotation better)")

    # ---------- Table 4: DM tests per unit on seed-averaged forecasts ----
    avg = (fc[fc.Seed >= 0].groupby(["Fold", "Coin", "Method", "Date"], as_index=False)
           .agg(Actual=("Actual", "first"), Forecast=("Forecast", "mean")))
    avg["QLIKE_t"] = qlike_series(avg["Actual"].to_numpy(), avg["Forecast"].to_numpy())
    rows = []
    for bits in BIT_WIDTHS:
        for variant in ["FWHT", "RFWHT"]:
            better = worse = 0
            for (fold, coin), g in avg.groupby(["Fold", "Coin"]):
                d = g[g.Method == f"Direct_W{bits}"].sort_values("Date")["QLIKE_t"].to_numpy()
                v = g[g.Method == f"{variant}_W{bits}"].sort_values("Date")["QLIKE_t"].to_numpy()
                stat, p = diebold_mariano(v, d)
                better += int(p < 0.05 and stat < 0)
                worse += int(p < 0.05 and stat > 0)
            rows.append({"Bits": bits, "Comparison": f"{variant} vs Direct",
                         "Units_significantly_better": better,
                         "Units_significantly_worse": worse,
                         "Units_total": avg.groupby(["Fold", "Coin"]).ngroups})
    t4 = pd.DataFrame(rows)
    save(t4, "table4_dm_counts.csv", "Table 4. DM tests (QLIKE, 5%) per coin-fold")

    # ---------- Table 5: market stress -----------------------------------
    regime_parts = []
    for coin in COINS:
        df = load_daily(coin)
        for fold in FOLDS:
            val_start, _, _ = fold_dates(fold)
            threshold = df.loc[df.Date < val_start, "RV"].quantile(STRESS_QUANTILE)
            part = df[["Date", "RV"]].copy()
            part["Fold"], part["Coin"] = fold, coin
            part["Regime"] = np.where(part["RV"] > threshold, "Stress", "Normal")
            regime_parts.append(part[["Fold", "Coin", "Date", "Regime"]])
    regimes = pd.concat(regime_parts)
    fcr = fc.merge(regimes, on=["Fold", "Coin", "Date"], how="left")

    per_seed = (fcr.groupby(["Regime", "Fold", "Coin", "Method", "Seed"], as_index=False)
                ["QLIKE_t"].mean())
    per_unit = per_seed.groupby(["Regime", "Fold", "Coin", "Method"], as_index=False)["QLIKE_t"].mean()
    counts = regimes.merge(fc[["Fold", "Coin", "Date"]].drop_duplicates(),
                           on=["Fold", "Coin", "Date"]).groupby("Regime").size()
    rows = []
    for regime, g in per_unit.groupby("Regime"):
        w = g.pivot_table(index=["Fold", "Coin"], columns="Method", values="QLIKE_t")
        for method in [m for m in order if m in w.columns]:
            rows.append({"Regime": regime, "Days": int(counts.get(regime, 0)),
                         "Method": method, "Mean_QLIKE": w[method].mean(),
                         "QLIKE_vs_FP32_%": 100 * (w[method] / w["FP32"] - 1).mean()})
    t5 = pd.DataFrame(rows)
    save(t5, "table5_stress_regimes.csv",
         f"Table 5. Normal vs stress days (stress = today's RV above training {int(STRESS_QUANTILE*100)}th pct)")

    # Does the rotation benefit change under stress? (units with stress days)
    rows = []
    stress_w = per_unit[per_unit.Regime == "Stress"].pivot_table(
        index=["Fold", "Coin"], columns="Method", values="QLIKE_t")
    normal_w = per_unit[per_unit.Regime == "Normal"].pivot_table(
        index=["Fold", "Coin"], columns="Method", values="QLIKE_t").loc[stress_w.index]
    for bits in BIT_WIDTHS:
        for variant in ["FWHT", "RFWHT"]:
            imp = lambda w: 100 * (w[f"Direct_W{bits}"] - w[f"{variant}_W{bits}"]) / w[f"Direct_W{bits}"]
            normal_imp, stress_imp = imp(normal_w), imp(stress_w)
            diff = (stress_imp - normal_imp).to_numpy()
            p = wilcoxon(stress_imp, normal_imp).pvalue if np.any(diff != 0) and len(diff) > 1 else 1.0
            rows.append({"Bits": bits, "Comparison": f"{variant} vs Direct",
                         "Units": len(stress_w),
                         "Normal_improvement_%": normal_imp.mean(),
                         "Stress_improvement_%": stress_imp.mean(),
                         "Wilcoxon_p": float(p)})
    t6 = pd.DataFrame(rows)
    t6["Wilcoxon_p_Holm"] = holm(t6["Wilcoxon_p"])
    save(t6, "table6_stress_interaction.csv", "Table 6. Rotation benefit: normal vs stress days")

    # ---------- Figure: QLIKE degradation vs bit width -------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for variant, marker in [("Direct", "o"), ("FWHT", "s"), ("RFWHT", "^")]:
        means, sems = [], []
        for bits in BIT_WIDTHS:
            deg = 100 * (wide["QLIKE"][f"{variant}_W{bits}"] / wide["QLIKE"]["FP32"] - 1)
            means.append(deg.mean())
            sems.append(deg.std(ddof=1) / np.sqrt(len(deg)))
        ax.errorbar(BIT_WIDTHS, means, yerr=sems, marker=marker, capsize=4, label=variant)
    for base, style in [("HAR", "--"), ("Persistence", ":")]:
        deg = 100 * (wide["QLIKE"][base] / wide["QLIKE"]["FP32"] - 1)
        ax.axhline(deg.mean(), linestyle=style, color="gray", label=f"{base} (reference)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(BIT_WIDTHS)
    ax.invert_xaxis()
    ax.set_xlabel("Weight bit width")
    ax.set_ylabel("QLIKE change vs FP32 LSTM (%)")
    ax.set_title("Quantization damage by method (mean ± SE over coin-fold units)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(R / "figure_qlike_vs_bits.png", dpi=200)
    print(f"\nFigure saved: {R / 'figure_qlike_vs_bits.png'}")


if __name__ == "__main__":
    main()
