from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "figures_bitcoin"

accuracy = pd.read_csv(
    BASE / "bitcoin_accuracy_results_20seeds.csv"
)
statistical = pd.read_csv(
    BASE / "bitcoin_statistical_results_20seeds.csv"
)

METHODS = ["FP32", "Direct_4bit", "FWHT_4bit"]
LABELS = ["FP32", "Direct 4-bit", "FWHT 4-bit"]
COLORS = ["#34495E", "#2980B9", "#16A085"]

assert len(accuracy) == 60
assert accuracy["Seed"].nunique() == 20
assert set(accuracy["Method"]) == set(METHODS)
assert not accuracy.duplicated(["Seed", "Method"]).any()
assert len(statistical) == 3

pivot = accuracy.pivot(
    index="Seed",
    columns="Method",
    values="RMSE"
)

assert pivot.shape == (20, 3)
assert not pivot.isna().any().any()

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "savefig.dpi": 300,
})


def save_figure(name):
    plt.tight_layout()
    plt.savefig(
        OUTPUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {name}.png and {name}.pdf")


def rmse_boxplot():
    values = [
        pivot[method].to_numpy()
        for method in METHODS
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    box = ax.boxplot(
        values,
        labels=LABELS,
        patch_artist=True,
        showmeans=True
    )

    for patch, color in zip(box["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    ax.set_title("Bitcoin Forecasting RMSE Across 20 Seeds")
    ax.set_ylabel("Test RMSE")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    save_figure("bitcoin_rmse_boxplot")


def paired_differences():
    comparisons = [
        ("Direct_4bit", "FP32"),
        ("FWHT_4bit", "FP32"),
        ("FWHT_4bit", "Direct_4bit")
    ]

    names = [
        "Direct − FP32",
        "FWHT − FP32",
        "FWHT − Direct"
    ]

    means = []
    lowers = []
    uppers = []

    for a, b in comparisons:
        difference = pivot[a] - pivot[b]
        n = len(difference)

        mean = difference.mean()
        se = difference.std(ddof=1) / np.sqrt(n)
        margin = stats.t.ppf(0.975, n - 1) * se

        means.append(mean)
        lowers.append(mean - margin)
        uppers.append(mean + margin)

    means = np.asarray(means)
    lowers = np.asarray(lowers)
    uppers = np.asarray(uppers)

    fig, ax = plt.subplots(figsize=(8.5, 5))

    x = np.arange(len(names))

    ax.errorbar(
        x,
        means,
        yerr=[means - lowers, uppers - means],
        fmt="o",
        color="#2980B9",
        capsize=6,
        markersize=8
    )

    ax.axhline(0, color="black", linestyle="--")

    ax.set_xticks(x, names)
    ax.set_ylabel("Paired RMSE Difference")
    ax.set_title(
        "Bitcoin Quantization Effects (95% Confidence Intervals)"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.3)

    save_figure("bitcoin_paired_rmse_differences")


def storage_accuracy():
    summary = accuracy.groupby("Method").agg(
        RMSE=("RMSE", "mean"),
        RMSE_SD=("RMSE", "std"),
        Bytes=("Model_Size_Bytes", "mean")
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for method, label, color in zip(
        METHODS, LABELS, COLORS
    ):
        row = summary.loc[method]

        ax.errorbar(
            row["Bytes"] / 1000,
            row["RMSE"],
            yerr=row["RMSE_SD"],
            fmt="o",
            color=color,
            capsize=5,
            markersize=9,
            label=label
        )

    ax.set_xlabel("Serialized Model Storage (KB)")
    ax.set_ylabel("Mean Test RMSE ± SD")
    ax.set_title("Bitcoin Storage–Accuracy Trade-off")
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend()

    save_figure("bitcoin_storage_accuracy")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("BITCOIN RESEARCH FIGURE GENERATION")
    print("=" * 60)

    rmse_boxplot()
    paired_differences()
    storage_accuracy()

    print("\nAll six Bitcoin figure files generated.")


if __name__ == "__main__":
    main()
