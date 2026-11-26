from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent

input_path = BASE / "solana_accuracy_results_20seeds.csv"
output_path = BASE / "solana_statistical_results_20seeds.csv"

assert input_path.is_file(), "Solana accuracy results missing"
assert not output_path.exists(), (
    "Solana statistical results already exist; refusing to overwrite"
)

df = pd.read_csv(input_path)

assert len(df) == 60
assert df["Seed"].nunique() == 20
assert not df.duplicated(["Seed", "Method"]).any()
assert np.isfinite(df["RMSE"]).all()

pivot = df.pivot(
    index="Seed",
    columns="Method",
    values="RMSE"
)

assert pivot.shape == (20, 3)
assert set(pivot.columns) == {
    "FP32", "Direct_4bit", "FWHT_4bit"
}
assert not pivot.isna().any().any()

comparisons = [
    ("Direct_4bit", "FP32"),
    ("FWHT_4bit", "FP32"),
    ("FWHT_4bit", "Direct_4bit"),
]

rows = []

for a, b in comparisons:
    x = pivot[a].to_numpy()
    y = pivot[b].to_numpy()

    differences = x - y
    n = len(differences)

    mean_diff = float(np.mean(differences))
    sd_diff = float(np.std(differences, ddof=1))
    se = sd_diff / np.sqrt(n)

    t_result = stats.ttest_rel(x, y)

    critical = stats.t.ppf(0.975, df=n - 1)

    ci_lower = mean_diff - critical * se
    ci_upper = mean_diff + critical * se

    rows.append({
        "Method_A": a,
        "Method_B": b,
        "N_Seeds": n,
        "Mean_RMSE_Difference": mean_diff,
        "CI_95_Lower": ci_lower,
        "CI_95_Upper": ci_upper,
        "Paired_T": float(t_result.statistic),
        "P_Unadjusted": float(t_result.pvalue),
        "A_Better_Seeds": int(np.sum(differences < 0)),
        "B_Better_Seeds": int(np.sum(differences > 0)),
    })

results = pd.DataFrame(rows)

# Holm step-down correction across the three comparisons.
p_values = results["P_Unadjusted"].to_numpy()
order = np.argsort(p_values)
adjusted = np.empty(len(p_values), dtype=float)

running_max = 0.0

for rank, index in enumerate(order):
    candidate = min(
        1.0,
        (len(p_values) - rank) * p_values[index]
    )
    running_max = max(running_max, candidate)
    adjusted[index] = running_max

results["P_Holm"] = adjusted
results["Significant_Holm_005"] = adjusted < 0.05

results.to_csv(output_path, index=False)

print("STEP 35T: SOLANA STATISTICAL ANALYSIS")
print("=" * 75)
print(results.to_string(index=False))
print("\nSaved:", output_path)
print("Bitcoin and Ethereum files: UNCHANGED")
print("\nSTEP 35T STATISTICAL ANALYSIS: PASSED")
