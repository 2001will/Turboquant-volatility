from __future__ import annotations

import json
import math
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "btc_processed.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

MODEL_PATH = MODELS_DIR / "transformer_baseline.pth"
SCALER_PATH = MODELS_DIR / "transformer_scaler.pkl"

RESULTS_PATH = RESULTS_DIR / "transformer_results.csv"
PREDICTIONS_PATH = RESULTS_DIR / "transformer_predictions.csv"
LOSS_PATH = RESULTS_DIR / "transformer_training_history.csv"
METADATA_PATH = RESULTS_DIR / "transformer_metadata.json"

FORECAST_FIGURE_PATH = FIGURES_DIR / "transformer_forecast.png"
LOSS_FIGURE_PATH = FIGURES_DIR / "transformer_training_loss.png"


SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

SEQUENCE_LENGTH = 14

MODEL_DIM = 32
NUM_HEADS = 4
NUM_LAYERS = 2
FEEDFORWARD_DIM = 64
DROPOUT = 0.10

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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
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
            f"Dataset missing columns: {sorted(missing)}"
        )

    df = df.sort_values("Date").reset_index(drop=True)

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Required columns contain missing values."
        )

    return df


def create_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    dates: np.ndarray,
    sequence_length: int,
):
    X = []
    y = []
    sequence_dates = []

    for end_index in range(
        sequence_length,
        len(features),
    ):
        start_index = end_index - sequence_length

        X.append(
            features[start_index:end_index]
        )

        y.append(
            targets[end_index]
        )

        sequence_dates.append(
            dates[end_index]
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32).reshape(-1, 1),
        np.asarray(sequence_dates),
    )


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        model_dim: int,
        max_length: int = 500,
    ) -> None:
        super().__init__()

        position = torch.arange(
            max_length,
            dtype=torch.float32,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                model_dim,
                2,
                dtype=torch.float32,
            )
            * (-math.log(10000.0) / model_dim)
        )

        encoding = torch.zeros(
            max_length,
            model_dim,
        )

        encoding[:, 0::2] = torch.sin(
            position * div_term
        )

        encoding[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "encoding",
            encoding.unsqueeze(0),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        sequence_length = x.size(1)

        return (
            x
            + self.encoding[:, :sequence_length]
        )


class VolatilityTransformer(nn.Module):
    def __init__(
        self,
        input_size: int,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()

        self.input_projection = nn.Linear(
            input_size,
            model_dim,
        )

        self.positional_encoding = PositionalEncoding(
            model_dim=model_dim,
            max_length=SEQUENCE_LENGTH + 10,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        self.output_layer = nn.Linear(
            model_dim,
            1,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        x = self.input_projection(x)

        x = self.positional_encoding(x)

        encoded = self.transformer_encoder(x)

        last_step = encoded[:, -1, :]

        return self.output_layer(
            last_step
        )


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
):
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
    model,
    loader,
    loss_function,
    device,
):
    model.eval()

    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = targets.to(device)

            predictions = model(features)

            loss = loss_function(
                predictions,
                targets,
            )

            batch_size = features.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_examples += batch_size

    return (
        total_loss
        / max(total_examples, 1)
    )


def predict(
    model,
    features,
    device,
):
    model.eval()

    with torch.no_grad():
        predictions = model(
            features.to(device)
        )

    return (
        predictions
        .detach()
        .cpu()
        .numpy()
    )


def main() -> None:
    set_random_seeds(SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    device = select_device()

    print("Transformer volatility forecasting experiment")
    print("=" * 55)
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

    train_end = int(
        total_rows * TRAIN_RATIO
    )

    validation_end = int(
        total_rows
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    feature_scaler.fit(
        raw_features[:train_end]
    )

    target_scaler.fit(
        raw_targets[:train_end]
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

    sequence_train_end = (
        train_end - SEQUENCE_LENGTH
    )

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

    X_test = X[
        sequence_validation_end:
    ]

    y_test = y[
        sequence_validation_end:
    ]

    test_dates = sequence_dates[
        sequence_validation_end:
    ]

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

    model = VolatilityTransformer(
        input_size=len(FEATURE_COLUMNS),
        model_dim=MODEL_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        feedforward_dim=FEEDFORWARD_DIM,
        dropout=DROPOUT,
    ).to(device)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    history = []

    training_start = time.perf_counter()

    print(f"Training sequences: {len(X_train)}")
    print(f"Validation sequences: {len(X_validation)}")
    print(f"Testing sequences: {len(X_test)}")
    print("\nTraining Transformer...")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total_examples = 0

        for batch_features, batch_targets in training_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad()

            predictions = model(
                batch_features
            )

            loss = loss_function(
                predictions,
                batch_targets,
            )

            if not torch.isfinite(loss):
                raise ValueError(
                    "Non-finite training loss."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            batch_size = batch_features.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_examples += batch_size

        training_loss = (
            total_loss
            / max(total_examples, 1)
        )

        validation_loss = evaluate_loss(
            model,
            validation_loader,
            loss_function,
            device,
        )

        history.append(
            {
                "Epoch": epoch,
                "Training_Loss": training_loss,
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
                f"Training loss: {training_loss:.8f} | "
                f"Validation loss: {validation_loss:.8f}"
            )

        if epochs_without_improvement >= PATIENCE:
            print(
                f"\nEarly stopping at epoch {epoch}."
            )
            break

    training_time = (
        time.perf_counter()
        - training_start
    )

    if best_state is None:
        raise RuntimeError(
            "No valid Transformer state was produced."
        )

    model.load_state_dict(best_state)
    model = model.to(device)

    inference_start = time.perf_counter()

    test_predictions_scaled = predict(
        model,
        X_test_tensor,
        device,
    )

    inference_time = (
        time.perf_counter()
        - inference_start
    )

    actual_test = target_scaler.inverse_transform(
        y_test_tensor.numpy()
    )

    predicted_test = target_scaler.inverse_transform(
        test_predictions_scaled
    )

    metrics = calculate_metrics(
        actual_test,
        predicted_test,
    )

    cpu_state = {
        name: tensor.detach().cpu()
        for name, tensor
        in model.state_dict().items()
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

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    model_size_bytes = MODEL_PATH.stat().st_size

    results_df = pd.DataFrame(
        [
            {
                "Model": "Transformer",
                "Device": str(device),
                "Sequence_Length": SEQUENCE_LENGTH,
                "Input_Features": len(FEATURE_COLUMNS),
                "Model_Dim": MODEL_DIM,
                "Num_Heads": NUM_HEADS,
                "Num_Layers": NUM_LAYERS,
                "Parameter_Count": parameter_count,
                "Model_Size_Bytes": model_size_bytes,
                "Train_Size": len(X_train),
                "Validation_Size": len(X_validation),
                "Test_Size": len(X_test),
                "Training_Time_Seconds": training_time,
                "Inference_Time_Seconds": inference_time,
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
                actual_test.reshape(-1)
            ),
            "Predicted_Volatility": (
                predicted_test.reshape(-1)
            ),
            "Residual": (
                actual_test.reshape(-1)
                - predicted_test.reshape(-1)
            ),
        }
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        LOSS_PATH,
        index=False,
    )

    metadata = {
        "model": "VolatilityTransformer",
        "seed": SEED,
        "device": str(device),
        "sequence_length": SEQUENCE_LENGTH,
        "model_dim": MODEL_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "feedforward_dim": FEEDFORWARD_DIM,
        "dropout": DROPOUT,
        "parameter_count": parameter_count,
        "model_size_bytes": model_size_bytes,
        "training_time_seconds": training_time,
        "inference_time_seconds": inference_time,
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
        label="Transformer forecast",
    )

    plt.title(
        "Transformer Forecast vs Actual Bitcoin Volatility"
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

    plt.title(
        "Transformer Training and Validation Loss"
    )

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

    print("\nTransformer experiment completed successfully.")
    print("-" * 55)

    for metric_name, metric_value in metrics.items():
        print(
            f"{metric_name}: "
            f"{metric_value:.8f}"
        )

    print(
        f"Parameters: "
        f"{parameter_count}"
    )

    print(
        f"Model size: "
        f"{model_size_bytes} bytes"
    )

    print(
        f"Training time: "
        f"{training_time:.4f} seconds"
    )

    print(
        f"Inference time: "
        f"{inference_time:.8f} seconds"
    )

    print(
        f"\nModel saved to: "
        f"{MODEL_PATH}"
    )

    print(
        f"Results saved to: "
        f"{RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()
