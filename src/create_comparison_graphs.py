import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

FIGURES_DIR.mkdir(exist_ok=True)

lstm_file = RESULTS_DIR / "lstm_quantization_ablation.csv"
transformer_file = RESULTS_DIR / "transformer_quantization_ablation.csv"

# ------------------------------------------------------------
# Load results
# ------------------------------------------------------------
lstm = pd.read_csv(lstm_file)
transformer = pd.read_csv(transformer_file)

print("\nLSTM columns:")
print(lstm.columns.tolist())

print("\nTransformer columns:")
print(transformer.columns.tolist())

# ------------------------------------------------------------
# Helper
# ------------------------------------------------------------
def save_plot(filename):
    path = FIGURES_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# FIGURE 1: Accuracy comparison
# ============================================================
merged_accuracy = pd.DataFrame({
    "Model": lstm["Model"],
    "LSTM": lstm["Accuracy_Percent"],
    "Transformer": transformer["Accuracy_Percent"]
})

ax = merged_accuracy.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Classification Accuracy Across Compression Settings")
ax.set_xlabel("Compression Configuration")
ax.set_ylabel("Accuracy (%)")
ax.legend(title="Architecture")

plt.xticks(rotation=35, ha="right")
save_plot("comparison_accuracy.png")


# ============================================================
# FIGURE 2: Precision comparison
# ============================================================
merged_precision = pd.DataFrame({
    "Model": lstm["Model"],
    "LSTM": lstm["Precision_Percent"],
    "Transformer": transformer["Precision_Percent"]
})

ax = merged_precision.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Precision Across Compression Settings")
ax.set_xlabel("Compression Configuration")
ax.set_ylabel("Precision (%)")
ax.legend(title="Architecture")

plt.xticks(rotation=35, ha="right")
save_plot("comparison_precision.png")


# ============================================================
# FIGURE 3: RMSE comparison
# ============================================================
merged_rmse = pd.DataFrame({
    "Model": lstm["Model"],
    "LSTM": lstm["RMSE"],
    "Transformer": transformer["RMSE"]
})

ax = merged_rmse.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Forecasting Error Across Compression Settings")
ax.set_xlabel("Compression Configuration")
ax.set_ylabel("RMSE")
ax.legend(title="Architecture")

plt.xticks(rotation=35, ha="right")
save_plot("comparison_rmse.png")


# ============================================================
# FIGURE 4: Storage reduction comparison
# ============================================================
merged_storage = pd.DataFrame({
    "Model": lstm["Model"],
    "LSTM": lstm["Storage_Reduction_Percent"],
    "Transformer": transformer["Storage_Reduction_Percent"]
})

ax = merged_storage.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Estimated Storage Reduction Across Compression Settings")
ax.set_xlabel("Compression Configuration")
ax.set_ylabel("Storage Reduction (%)")
ax.legend(title="Architecture")

plt.xticks(rotation=35, ha="right")
save_plot("comparison_storage_reduction.png")


# ============================================================
# FIGURE 5: Compression vs accuracy trade-off
# ============================================================
plt.figure(figsize=(9, 6))

plt.scatter(
    lstm["Storage_Reduction_Percent"],
    lstm["Accuracy_Percent"],
    s=90,
    label="LSTM"
)

plt.scatter(
    transformer["Storage_Reduction_Percent"],
    transformer["Accuracy_Percent"],
    s=90,
    label="Transformer"
)

for _, row in lstm.iterrows():
    plt.annotate(
        row["Model"],
        (row["Storage_Reduction_Percent"], row["Accuracy_Percent"]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

for _, row in transformer.iterrows():
    plt.annotate(
        row["Model"],
        (row["Storage_Reduction_Percent"], row["Accuracy_Percent"]),
        xytext=(5, -12),
        textcoords="offset points",
        fontsize=8
    )

plt.title("Compression–Accuracy Trade-off")
plt.xlabel("Storage Reduction (%)")
plt.ylabel("Accuracy (%)")
plt.legend()

save_plot("compression_vs_accuracy.png")


# ============================================================
# FIGURE 6: Compression vs RMSE trade-off
# ============================================================
plt.figure(figsize=(9, 6))

plt.scatter(
    lstm["Storage_Reduction_Percent"],
    lstm["RMSE"],
    s=90,
    label="LSTM"
)

plt.scatter(
    transformer["Storage_Reduction_Percent"],
    transformer["RMSE"],
    s=90,
    label="Transformer"
)

for _, row in lstm.iterrows():
    plt.annotate(
        row["Model"],
        (row["Storage_Reduction_Percent"], row["RMSE"]),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

for _, row in transformer.iterrows():
    plt.annotate(
        row["Model"],
        (row["Storage_Reduction_Percent"], row["RMSE"]),
        xytext=(5, -12),
        textcoords="offset points",
        fontsize=8
    )

plt.title("Compression–Forecast Error Trade-off")
plt.xlabel("Storage Reduction (%)")
plt.ylabel("RMSE")
plt.legend()

save_plot("compression_vs_rmse.png")


# ============================================================
# FIGURE 7: FWHT effect on LSTM
# ============================================================
lstm_pairs = pd.DataFrame({
    "Bit Width": ["8-bit", "4-bit", "3-bit"],
    "Direct Quantization": [
        lstm.loc[lstm["Model"] == "8-bit Quantization", "Accuracy_Percent"].iloc[0],
        lstm.loc[lstm["Model"] == "4-bit Quantization", "Accuracy_Percent"].iloc[0],
        lstm.loc[lstm["Model"] == "3-bit Quantization", "Accuracy_Percent"].iloc[0]
    ],
    "FWHT": [
        lstm.loc[lstm["Model"] == "8-bit FWHT", "Accuracy_Percent"].iloc[0],
        lstm.loc[lstm["Model"] == "4-bit FWHT", "Accuracy_Percent"].iloc[0],
        lstm.loc[lstm["Model"] == "3-bit FWHT", "Accuracy_Percent"].iloc[0]
    ]
})

ax = lstm_pairs.set_index("Bit Width").plot(
    kind="bar",
    figsize=(9, 6)
)

ax.set_title("Effect of FWHT Rotation on LSTM Accuracy")
ax.set_xlabel("Quantization Level")
ax.set_ylabel("Accuracy (%)")
ax.legend(title="Compression Method")

plt.xticks(rotation=0)
save_plot("lstm_fwht_effect.png")


# ============================================================
# FIGURE 8: FWHT effect on Transformer
# ============================================================
transformer_pairs = pd.DataFrame({
    "Bit Width": ["8-bit", "4-bit", "3-bit"],
    "Direct Quantization": [
        transformer.loc[
            transformer["Model"] == "8-bit Quantization",
            "Accuracy_Percent"
        ].iloc[0],

        transformer.loc[
            transformer["Model"] == "4-bit Quantization",
            "Accuracy_Percent"
        ].iloc[0],

        transformer.loc[
            transformer["Model"] == "3-bit Quantization",
            "Accuracy_Percent"
        ].iloc[0]
    ],

    "FWHT": [
        transformer.loc[
            transformer["Model"] == "8-bit FWHT",
            "Accuracy_Percent"
        ].iloc[0],

        transformer.loc[
            transformer["Model"] == "4-bit FWHT",
            "Accuracy_Percent"
        ].iloc[0],

        transformer.loc[
            transformer["Model"] == "3-bit FWHT",
            "Accuracy_Percent"
        ].iloc[0]
    ]
})

ax = transformer_pairs.set_index("Bit Width").plot(
    kind="bar",
    figsize=(9, 6)
)

ax.set_title("Effect of FWHT Rotation on Transformer Accuracy")
ax.set_xlabel("Quantization Level")
ax.set_ylabel("Accuracy (%)")
ax.legend(title="Compression Method")

plt.xticks(rotation=0)
save_plot("transformer_fwht_effect.png")


print("\nAll comparison figures created successfully.")