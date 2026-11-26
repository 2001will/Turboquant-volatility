from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--coin",
    type=str,
    choices=["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD"],
    required=True,
)
parser.add_argument(
    "--train-end",
    type=int,
    required=True,
)
parser.add_argument(
    "--validation-end",
    type=int,
    required=True,
)
parser.add_argument(
    "--fold",
    type=str,
    required=True,
)
parser.add_argument(
    "--test-end",
    type=int,
    required=True,
)
args = parser.parse_args()

EXPERIMENT_ROOT = (
    PROJECT_ROOT / "experiments" / "walk_forward"
    / "outputs" / args.fold / args.coin / f"seed_{args.seed}"
)

DATA_PATH = (
    PROJECT_ROOT / "data"
    / f"{args.coin.lower().replace('-', '_')}_processed.csv"
)
MODELS_DIR = EXPERIMENT_ROOT / "models"
RESULTS_DIR = EXPERIMENT_ROOT / "results"
FIGURES_DIR = EXPERIMENT_ROOT / "figures"

MODEL_PATH = MODELS_DIR / "lstm_baseline.pth"
SCALER_PATH = MODELS_DIR / "lstm_scaler.pkl"
RESULTS_PATH = RESULTS_DIR / "lstm_results.csv"
PREDICTIONS_PATH = RESULTS_DIR / "lstm_predictions.csv"
LOSS_PATH = RESULTS_DIR / "lstm_training_history.csv"
METADATA_PATH = RESULTS_DIR / "lstm_metadata.json"

FORECAST_FIGURE_PATH = FIGURES_DIR / "lstm_forecast.png"
LOSS_FIGURE_PATH = FIGURES_DIR / "lstm_training_loss.png"

SEED = args.seed
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

SEQUENCE_LENGTH = 14
HIDDEN_SIZE = 32
NUM_LAYERS = 1
DROPOUT = 0.0

BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 150
PATIENCE = 20

FEATURE_COLUMNS = [
    "Volatility_7D",
    "Log_Return",
    "Volume_Log",
    "Price_Range",
    "Close_Change",
]

TARGET_COLUMN = "Target_Next_Volatility"


def set_random_seeds(seed: int) -> None:
    """Make the experiment more reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device() -> torch.device:
    """Use Apple GPU acceleration when available."""

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_data() -> pd.DataFrame:
    """Load and validate the processed dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {DATA_PATH}. "
            "Run preprocess.py first."
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"],
    )

    required_columns = [
        "Date",
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    missing = set(required_columns).difference(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing)}"
        )

    df = df.sort_values("Date").reset_index(drop=True)

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Dataset contains missing values in required columns."
        )

    return df


def create_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    dates: np.ndarray,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create rolling input windows and next-day targets."""

    sequences: list[np.ndarray] = []
    sequence_targets: list[float] = []
    sequence_dates: list[np.datetime64] = []

    for end_index in range(
        sequence_length,
        len(features),
    ):
        start_index = end_index - sequence_length

        sequences.append(
            features[start_index:end_index]
        )

        sequence_targets.append(
            targets[end_index - 1]
        )

        sequence_dates.append(
            dates[end_index]
        )

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(sequence_targets, dtype=np.float32).reshape(-1, 1),
        np.asarray(sequence_dates),
    )


class VolatilityLSTM(nn.Module):
    """LSTM network for next-day volatility prediction."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()

        effective_dropout = (
            dropout if num_layers > 1 else 0.0
        )

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )

        self.output_layer = nn.Linear(
            hidden_size,
            1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)

        last_time_step = output[:, -1, :]

        prediction = self.output_layer(
            last_time_step
        )

        return prediction


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate forecasting metrics."""

    actual_flat = actual.reshape(-1)
    predicted_flat = predicted.reshape(-1)

    rmse = float(
        np.sqrt(
            mean_squared_error(
                actual_flat,
                predicted_flat,
            )
        )
    )

    mae = float(
        mean_absolute_error(
            actual_flat,
            predicted_flat,
        )
    )

    r2 = float(
        r2_score(
            actual_flat,
            predicted_flat,
        )
    )

    epsilon = 1e-8

    mape = float(
        np.mean(
            np.abs(
                (actual_flat - predicted_flat)
                / np.maximum(
                    np.abs(actual_flat),
                    epsilon,
                )
            )
        )
        * 100
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE_Percent": mape,
        "R2": r2,
    }


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    """Calculate average loss without updating weights."""

    model.eval()

    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            predictions = model(batch_features)
            loss = loss_function(
                predictions,
                batch_targets,
            )

            batch_size = batch_features.size(0)

            total_loss += loss.item() * batch_size
            total_examples += batch_size

    return total_loss / max(total_examples, 1)


def predict(
    model: nn.Module,
    features: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Run model inference."""

    model.eval()

    with torch.no_grad():
        predictions = model(
            features.to(device)
        )

    return predictions.detach().cpu().numpy()


def main() -> None:
    set_random_seeds(SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    device = select_device()

    print("LSTM volatility forecasting experiment")
    print("=" * 50)
    print(f"Device: {device}")

    df = load_data()

    raw_features = df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=np.float64)

    raw_targets = df[
        [TARGET_COLUMN]
    ].to_numpy(dtype=np.float64)

    dates = df["Date"].to_numpy()

    total_rows = len(df)

    train_end = args.train_end

    validation_end = args.validation_end
    test_end = args.test_end

    if not (
        SEQUENCE_LENGTH < train_end
        < validation_end
        < test_end
        <= total_rows
    ):
        raise ValueError(
            "Expected SEQUENCE_LENGTH < train_end "
            "< validation_end < test_end <= total_rows."
        )

    if train_end <= SEQUENCE_LENGTH:
        raise ValueError(
            "Training set is too small for the sequence length."
        )

    # Important:
    # Scalers are fitted only on training data.
    # This avoids information leakage from future observations.
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    feature_scaler.fit(
        raw_features[:train_end]
    )

    target_scaler.fit(
        raw_targets[:train_end - 1]
    )

    scaled_features = feature_scaler.transform(
        raw_features
    )

    scaled_targets = target_scaler.transform(
        raw_targets
    )

    X, y, sequence_dates = create_sequences(
        scaled_features,
        scaled_targets,
        dates,
        SEQUENCE_LENGTH,
    )

    # Account for the observations removed when sequences were created.
    sequence_train_end = train_end - SEQUENCE_LENGTH
    sequence_validation_end = (
        validation_end - SEQUENCE_LENGTH
    )

    X_train = X[:sequence_train_end]
    y_train = y[:sequence_train_end]

    X_validation = X[
        sequence_train_end:
        sequence_validation_end
    ]
    y_validation = y[
        sequence_train_end:
        sequence_validation_end
    ]

    sequence_test_end = test_end - SEQUENCE_LENGTH

    X_test = X[
        sequence_validation_end:sequence_test_end
    ]
    y_test = y[
        sequence_validation_end:sequence_test_end
    ]

    test_dates = sequence_dates[
        sequence_validation_end:sequence_test_end
    ]

    if min(
        len(X_train),
        len(X_validation),
        len(X_test),
    ) == 0:
        raise ValueError(
            "One or more dataset partitions are empty."
        )

    X_train_tensor = torch.tensor(
        X_train,
        dtype=torch.float32,
    )

    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.float32,
    )

    X_validation_tensor = torch.tensor(
        X_validation,
        dtype=torch.float32,
    )

    y_validation_tensor = torch.tensor(
        y_validation,
        dtype=torch.float32,
    )

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
    )

    y_test_tensor = torch.tensor(
        y_test,
        dtype=torch.float32,
    )

    training_loader = DataLoader(
        TensorDataset(
            X_train_tensor,
            y_train_tensor,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    validation_loader = DataLoader(
        TensorDataset(
            X_validation_tensor,
            y_validation_tensor,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = VolatilityLSTM(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    best_state: dict[str, torch.Tensor] | None = None

    training_history: list[dict[str, float]] = []

    training_start = time.perf_counter()

    print(f"Total processed rows: {total_rows}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Training sequences: {len(X_train)}")
    print(f"Validation sequences: {len(X_validation)}")
    print(f"Testing sequences: {len(X_test)}")
    print(f"Input features: {len(FEATURE_COLUMNS)}")
    print("\nTraining model...")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_training_loss = 0.0
        total_training_examples = 0

        for batch_features, batch_targets in training_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad()

            predictions = model(batch_features)

            loss = loss_function(
                predictions,
                batch_targets,
            )

            if not torch.isfinite(loss):
                raise ValueError(
                    "Training produced a non-finite loss."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            batch_size = batch_features.size(0)

            total_training_loss += (
                loss.item() * batch_size
            )

            total_training_examples += batch_size

        average_training_loss = (
            total_training_loss
            / max(total_training_examples, 1)
        )

        validation_loss = evaluate_loss(
            model,
            validation_loader,
            loss_function,
            device,
        )

        training_history.append(
            {
                "Epoch": epoch,
                "Training_Loss": average_training_loss,
                "Validation_Loss": validation_loss,
            }
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor
                in model.state_dict().items()
            }

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Training loss: "
                f"{average_training_loss:.8f} | "
                f"Validation loss: "
                f"{validation_loss:.8f}"
            )

        if epochs_without_improvement >= PATIENCE:
            print(
                f"\nEarly stopping at epoch {epoch}."
            )
            break

    training_seconds = (
        time.perf_counter() - training_start
    )

    if best_state is None:
        raise RuntimeError(
            "No valid model state was produced."
        )

    model.load_state_dict(best_state)
    model = model.to(device)
    model.eval()

    inference_start = time.perf_counter()

    test_predictions_scaled = predict(
        model,
        X_test_tensor,
        device,
    )

    inference_seconds = (
        time.perf_counter() - inference_start
    )

    actual_test_values = (
        target_scaler.inverse_transform(
            y_test_tensor.numpy()
        )
    )

    predicted_test_values = (
        target_scaler.inverse_transform(
            test_predictions_scaled
        )
    )

    metrics = calculate_metrics(
        actual=actual_test_values,
        predicted=predicted_test_values,
    )

    # Save a CPU state dictionary for maximum portability.
    cpu_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }

    torch.save(
        cpu_state,
        MODEL_PATH,
    )

    with SCALER_PATH.open("wb") as file:
        pickle.dump(
            {
                "feature_scaler": feature_scaler,
                "target_scaler": target_scaler,
                "feature_columns": FEATURE_COLUMNS,
                "target_column": TARGET_COLUMN,
            },
            file,
        )

    model_size_bytes = MODEL_PATH.stat().st_size
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    results_df = pd.DataFrame(
        [
            {
                "Model": "LSTM",
                "Device": str(device),
                "Sequence_Length": SEQUENCE_LENGTH,
                "Input_Features": len(FEATURE_COLUMNS),
                "Hidden_Size": HIDDEN_SIZE,
                "Number_of_Layers": NUM_LAYERS,
                "Parameter_Count": parameter_count,
                "Model_Size_Bytes": model_size_bytes,
                "Train_Size": len(X_train),
                "Validation_Size": len(X_validation),
                "Test_Size": len(X_test),
                "Training_Time_Seconds": training_seconds,
                "Inference_Time_Seconds": inference_seconds,
                **metrics,
            }
        ]
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    predictions_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(test_dates),
            "Actual_Volatility": (
                actual_test_values.reshape(-1)
            ),
            "Predicted_Volatility": (
                predicted_test_values.reshape(-1)
            ),
            "Residual": (
                actual_test_values.reshape(-1)
                - predicted_test_values.reshape(-1)
            ),
        }
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    history_df = pd.DataFrame(
        training_history
    )

    history_df.to_csv(
        LOSS_PATH,
        index=False,
    )

    metadata = {
        "model": "VolatilityLSTM",
        "seed": SEED,
        "device": str(device),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "sequence_length": SEQUENCE_LENGTH,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "maximum_epochs": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "epochs_completed": len(training_history),
        "best_validation_loss": best_validation_loss,
        "parameter_count": parameter_count,
        "model_size_bytes": model_size_bytes,
        "training_time_seconds": training_seconds,
        "inference_time_seconds": inference_seconds,
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    plt.figure(figsize=(12, 6))
    plt.plot(
        predictions_df["Date"],
        predictions_df["Actual_Volatility"],
        label="Actual volatility",
    )
    plt.plot(
        predictions_df["Date"],
        predictions_df["Predicted_Volatility"],
        label="LSTM forecast",
    )
    plt.title(
        "LSTM Forecast vs Actual Bitcoin Volatility"
    )
    plt.xlabel("Date")
    plt.ylabel("Next-day seven-day volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FORECAST_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(
        history_df["Epoch"],
        history_df["Training_Loss"],
        label="Training loss",
    )
    plt.plot(
        history_df["Epoch"],
        history_df["Validation_Loss"],
        label="Validation loss",
    )
    plt.title("LSTM Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean squared error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        LOSS_FIGURE_PATH,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("\nLSTM experiment completed successfully.")
    print("-" * 50)

    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.8f}")

    print(f"Parameters: {parameter_count}")
    print(f"Model size: {model_size_bytes} bytes")
    print(
        f"Training time: "
        f"{training_seconds:.4f} seconds"
    )
    print(
        f"Inference time: "
        f"{inference_seconds:.6f} seconds"
    )

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Scalers saved to: {SCALER_PATH}")
    print(f"Results saved to: {RESULTS_PATH}")
    print(
        f"Predictions saved to: "
        f"{PREDICTIONS_PATH}"
    )
    print(
        f"Training history saved to: "
        f"{LOSS_PATH}"
    )
    print(
        f"Forecast figure saved to: "
        f"{FORECAST_FIGURE_PATH}"
    )
    print(
        f"Loss figure saved to: "
        f"{LOSS_FIGURE_PATH}"
    )


if __name__ == "__main__":
    main()
