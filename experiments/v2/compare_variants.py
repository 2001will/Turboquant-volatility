"""
Compare the per-coin LSTM, the pooled LSTM and HAR side by side.

    python experiments/v2/compare_variants.py

Needs both experiments evaluated first:
    experiments/v2/results/run_metrics.csv          (per-coin)
    experiments/v2/results_pooled/run_metrics.csv   (pooled)

Writes experiments/v2/results_pooled/table7_percoin_vs_pooled.csv (+ summary).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config_v2 import BIT_WIDTHS, ROOT
from stats_v2 import holm, paired_comparison

BASE = ROOT / "experiments" / "v2"


def unit_qlike(path) -> pd.DataFrame:
    runs = pd.read_csv(path)
    return runs.groupby(["Fold", "Coin", "Method"])["QLIKE"].mean().unstack("Method")


def main() -> None:
    per = unit_qlike(BASE / "results" / "run_metrics.csv")
    pool = unit_qlike(BASE / "results_pooled" / "run_metrics.csv")
    pool = pool.loc[per.index]

    # 1. Unit-by-unit table
    table = pd.DataFrame({
        "HAR": per["HAR"],
        "LSTM_percoin": per["FP32"],
        "LSTM_pooled": pool["FP32"],
        "Pooled_RFWHT_W2": pool["RFWHT_W2"],
        "Pooled_Direct_W2": pool["Direct_W2"],
    }).reset_index()
    table["Best_FP32_model"] = table[["HAR", "LSTM_percoin", "LSTM_pooled"]].idxmin(axis=1)
    out = BASE / "results_pooled" / "table7_percoin_vs_pooled.csv"
    table.to_csv(out, index=False)
    print("=== QLIKE per coin-fold (lower = better)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 2. Paired tests (improvement > 0 = second model better)
    tests = [
        ("Pooled LSTM vs per-coin LSTM", per["FP32"], pool["FP32"]),
        ("Pooled LSTM vs HAR", per["HAR"], pool["FP32"]),
        ("Per-coin LSTM vs HAR", per["HAR"], per["FP32"]),
    ]
    for bits in BIT_WIDTHS:
        tests.append((f"Pooled RFWHT_W{bits} vs HAR", per["HAR"], pool[f"RFWHT_W{bits}"]))
    rows = [{"Comparison": name, **paired_comparison(a, b)} for name, a, b in tests]
    summary = pd.DataFrame(rows)
    summary["Wilcoxon_p_Holm"] = holm(summary["Wilcoxon_p"])
    summary.to_csv(BASE / "results_pooled" / "table7_summary.csv", index=False)
    print("\n=== Paired comparisons on 20 coin-fold units (Improvement > 0 = second model better)")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print("\nMean QLIKE:  HAR {:.4f} | per-coin LSTM {:.4f} | pooled LSTM {:.4f}".format(
        per["HAR"].mean(), per["FP32"].mean(), pool["FP32"].mean()))
    print("Units where each FP32 model is best:")
    print(table["Best_FP32_model"].value_counts().to_string())


if __name__ == "__main__":
    main()
