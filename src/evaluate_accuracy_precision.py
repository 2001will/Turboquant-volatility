from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "btc_processed.csv"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_lstm_predictions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "lstm_accuracy_precision_results.csv"
)

FIGURE_PATH = (
    PROJECT_ROOT
    / "figures"
    / "lstm_accuracy_precision_comparison.png"
)

ORIGINAL_CM_PATH = (
    PROJECT_ROOT
    / "results"
    / "original_lstm_confusion_matrix.csv"
)

TURBO_CM_PATH = (
    PROJECT_ROOT
    / "results"
    / "turboquant_lstm_confusion_matrix.csv"
)

TRAIN_RATIO = 0.70


def calculate_classification_metrics(
    actual_class: np.ndarray,
    predicted_class: np.ndarray,
) -> dict[str, float]:

    return {
        "Accuracy": accuracy_score(
            actual_class,
            predicted_class,
        ),
        "Precision": precision_score(
            actual_class,
            predicted_class,
            zero_division=0,
        ),
        "Recall": recall_score(
            actual_class,
            predicted_class,
            zero_division=0,
        ),
        "F1_Score": f1_score(
            actual_class,
            predicted_class,
            zero_division=0,
        ),
    }


def main() -> None:

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset missing: {DATA_PATH}"
        )

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            "TurboQuant predictions are missing. "
            "Run evaluate_turboquant_lstm.py first."
        )

    # -------------------------------------------------
    # 1. Determine threshold from TRAINING DATA ONLY
    # -------------------------------------------------

    full_data = pd.read_csv(DATA_PATH)

    train_end = int(
        len(full_data) * TRAIN_RATIO
    )

    training_targets = full_data[
        "Target_Next_Volatility"
    ].iloc[:train_end]

    volatility_threshold = float(
        training_targets.median()
    )

    # -------------------------------------------------
    # 2. Load SAME test predictions for both models
    # -------------------------------------------------

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    required_columns = [
        "Actual_Volatility",
        "Original_LSTM_Prediction",
        "TurboQuant_LSTM_Prediction",
    ]

    missing = set(required_columns).difference(
        predictions.columns
    )

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    actual = predictions[
        "Actual_Volatility"
    ].to_numpy()

    original_prediction = predictions[
        "Original_LSTM_Prediction"
    ].to_numpy()

    turbo_prediction = predictions[
        "TurboQuant_LSTM_Prediction"
    ].to_numpy()

    # -------------------------------------------------
    # 3. Convert regression values to HIGH / LOW classes
    # -------------------------------------------------

    actual_class = (
        actual >= volatility_threshold
    ).astype(int)

    original_class = (
        original_prediction
        >= volatility_threshold
    ).astype(int)

    turbo_class = (
        turbo_prediction
        >= volatility_threshold
    ).astype(int)

    # -------------------------------------------------
    # 4. Calculate classification metrics
    # -------------------------------------------------

    original_metrics = (
        calculate_classification_metrics(
            actual_class,
            original_class,
        )
    )

    turbo_metrics = (
        calculate_classification_metrics(
            actual_class,
            turbo_class,
        )
    )

    # -------------------------------------------------
    # 5. Confusion matrices
    # -------------------------------------------------

    original_cm = confusion_matrix(
        actual_class,
        original_class,
        labels=[0, 1],
    )

    turbo_cm = confusion_matrix(
        actual_class,
        turbo_class,
        labels=[0, 1],
    )

    cm_labels = [
        "Actual Low",
        "Actual High",
    ]

    original_cm_df = pd.DataFrame(
        original_cm,
        index=cm_labels,
        columns=[
            "Predicted Low",
            "Predicted High",
        ],
    )

    turbo_cm_df = pd.DataFrame(
        turbo_cm,
        index=cm_labels,
        columns=[
            "Predicted Low",
            "Predicted High",
        ],
    )

    original_cm_df.to_csv(
        ORIGINAL_CM_PATH
    )

    turbo_cm_df.to_csv(
        TURBO_CM_PATH
    )

    # -------------------------------------------------
    # 6. Results table
    # -------------------------------------------------

    results = pd.DataFrame(
        [
            {
                "Model": "Original LSTM",
                "Threshold": volatility_threshold,
                **original_metrics,
            },
            {
                "Model": "TurboQuant-Inspired LSTM",
                "Threshold": volatility_threshold,
                **turbo_metrics,
            },
        ]
    )

    # Percentage versions for presentation.
    results["Accuracy_Percent"] = (
        results["Accuracy"] * 100
    )

    results["Precision_Percent"] = (
        results["Precision"] * 100
    )

    results["Recall_Percent"] = (
        results["Recall"] * 100
    )

    results["F1_Percent"] = (
        results["F1_Score"] * 100
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # -------------------------------------------------
    # 7. Comparison graph
    # -------------------------------------------------

    plot_data = results[
        [
            "Model",
            "Accuracy_Percent",
            "Precision_Percent",
            "Recall_Percent",
            "F1_Percent",
        ]
    ].set_index("Model")

    axis = plot_data.plot(
        kind="bar",
        figsize=(11, 6),
    )

    axis.set_title(
        "Original LSTM vs TurboQuant LSTM: "
        "Classification Performance"
    )

    axis.set_ylabel("Performance (%)")
    axis.set_xlabel("Model")

    axis.set_ylim(0, 100)

    axis.tick_params(
        axis="x",
        rotation=0,
    )

    axis.legend(
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
        ]
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # -------------------------------------------------
    # 8. Terminal report
    # -------------------------------------------------

    print("\nLSTM ACCURACY & PRECISION EVALUATION")
    print("=" * 65)

    print(
        f"\nHigh-volatility threshold "
        f"(training median): "
        f"{volatility_threshold:.8f}"
    )

    print(
        "\nHIGH volatility is treated "
        "as the positive class."
    )

    print("\nResults:")

    display_columns = [
        "Model",
        "Accuracy_Percent",
        "Precision_Percent",
        "Recall_Percent",
        "F1_Percent",
    ]

    print(
        results[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print(
        "\nOriginal LSTM confusion matrix:"
    )
    print(original_cm_df)

    print(
        "\nTurboQuant LSTM confusion matrix:"
    )
    print(turbo_cm_df)

    accuracy_change = (
        turbo_metrics["Accuracy"]
        - original_metrics["Accuracy"]
    ) * 100

    precision_change = (
        turbo_metrics["Precision"]
        - original_metrics["Precision"]
    ) * 100

    print("\nEffect of TurboQuant")
    print("-" * 40)

    print(
        f"Accuracy change: "
        f"{accuracy_change:+.2f} percentage points"
    )

    print(
        f"Precision change: "
        f"{precision_change:+.2f} percentage points"
    )

    print(
        f"\nResults saved to: {OUTPUT_PATH}"
    )

    print(
        f"Graph saved to: {FIGURE_PATH}"
    )


if __name__ == "__main__":
    main()
