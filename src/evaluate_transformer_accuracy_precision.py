from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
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
    / "turboquant_transformer_predictions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "transformer_accuracy_precision_results.csv"
)

TRAIN_RATIO = 0.70


def main():

    full_data = pd.read_csv(
        DATA_PATH
    )

    train_end = int(
        len(full_data) * TRAIN_RATIO
    )

    threshold = (
        full_data[
            "Target_Next_Volatility"
        ]
        .iloc[:train_end]
        .median()
    )

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    actual_class = (
        predictions[
            "Actual_Volatility"
        ]
        >= threshold
    ).astype(int)

    original_class = (
        predictions[
            "Original_Transformer_Prediction"
        ]
        >= threshold
    ).astype(int)

    compressed_class = (
        predictions[
            "TurboQuant_Transformer_Prediction"
        ]
        >= threshold
    ).astype(int)

    rows = []

    for name, predicted in [
        (
            "Original Transformer",
            original_class,
        ),
        (
            "TurboQuant-Inspired Transformer",
            compressed_class,
        ),
    ]:

        rows.append(
            {
                "Model": name,
                "Accuracy": (
                    accuracy_score(
                        actual_class,
                        predicted,
                    )
                ),
                "Precision": (
                    precision_score(
                        actual_class,
                        predicted,
                        zero_division=0,
                    )
                ),
                "Recall": (
                    recall_score(
                        actual_class,
                        predicted,
                        zero_division=0,
                    )
                ),
                "F1": (
                    f1_score(
                        actual_class,
                        predicted,
                        zero_division=0,
                    )
                ),
            }
        )

    results = pd.DataFrame(rows)

    for column in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
    ]:
        results[
            f"{column}_Percent"
        ] = (
            results[column]
            * 100
        )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        "\nTransformer Accuracy "
        "and Precision"
    )

    print("=" * 55)

    print(
        results[
            [
                "Model",
                "Accuracy_Percent",
                "Precision_Percent",
                "Recall_Percent",
                "F1_Percent",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.2f}"
            ),
        )
    )


if __name__ == "__main__":
    main()

