from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("experiments/multi_seed")
OUTPUT = BASE / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE / "consolidated_results.csv")

methods = ["FP32", "Direct_4bit", "FWHT_4bit"]
labels = ["FP32", "Direct 4-bit", "FWHT 4-bit"]
colors = ["#34495E", "#2980B9", "#16A085"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})

def save_figure(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT / f"{filename}.png", dpi=300, bbox_inches="tight")
    plt.savefig(OUTPUT / f"{filename}.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}.png and {filename}.pdf")

def plot_metric(metric, ylabel, title, filename, scale=1):
    means = []
    stds = []

    for method in methods:
        values = df.loc[df["Method"] == method, metric] * scale
        means.append(values.mean())
        stds.append(values.std(ddof=1))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    x = np.arange(len(methods))

    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=6,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        error_kw={"elinewidth": 1.3},
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

    save_figure(filename)

plot_metric(
    "RMSE",
    "RMSE",
    "Forecasting Error Across Five Seeds",
    "figure_1_forecasting_rmse",
)

plot_metric(
    "Model_Size_Bytes",
    "Model Size (KB)",
    "Serialized Model Storage",
    "figure_2_model_storage",
    scale=1/1000,
)

plot_metric(
    "Latency_ms",
    "Latency (ms per prediction)",
    "Raspberry Pi 5 Inference Latency",
    "figure_3_edge_latency",
)

plot_metric(
    "Incremental_RSS_MiB",
    "Incremental Process RSS (MiB)",
    "Raspberry Pi 5 Runtime Memory",
    "figure_4_edge_memory",
)

print("\nAll four research figures generated successfully.")
