from pathlib import Path
import copy
import time

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parent.parent

FP32_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "lstm_baseline.pth"
)

EDGE_DIR = (
    PROJECT_ROOT
    / "edge_models"
)

EDGE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FP32_EDGE_PATH = (
    EDGE_DIR
    / "lstm_fp32_torchscript.pt"
)

INT8_EDGE_PATH = (
    EDGE_DIR
    / "lstm_int8_torchscript.pt"
)


SEQUENCE_LENGTH = 14
INPUT_SIZE = 5
HIDDEN_SIZE = 32
NUM_LAYERS = 1


class VolatilityLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
        )

        self.output_layer = nn.Linear(
            HIDDEN_SIZE,
            1,
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_time_step = output[:, -1, :]

        prediction = self.output_layer(
            last_time_step
        )

        return prediction


print("\nINT8 LSTM CREATION")
print("=" * 60)


# --------------------------------------------------
# Load FP32 model
# --------------------------------------------------

print("\nLoading FP32 LSTM...")

fp32_model = VolatilityLSTM()

state_dict = torch.load(
    FP32_MODEL_PATH,
    map_location="cpu",
    weights_only=True,
)

fp32_model.load_state_dict(
    state_dict
)

fp32_model.eval()

print("FP32 model loaded.")


# --------------------------------------------------
# Quantize model
# --------------------------------------------------

print(
    "\nApplying dynamic INT8 quantization..."
)

model_to_quantize = copy.deepcopy(
    fp32_model
)

int8_model = torch.ao.quantization.quantize_dynamic(
    model_to_quantize,
    {
        nn.LSTM,
        nn.Linear,
    },
    dtype=torch.qint8,
)

int8_model.eval()

print("INT8 quantization completed.")


# --------------------------------------------------
# Show resulting architecture
# --------------------------------------------------

print("\nQuantized model:")
print(int8_model)


# --------------------------------------------------
# Test input
# --------------------------------------------------

example_input = torch.randn(
    1,
    SEQUENCE_LENGTH,
    INPUT_SIZE,
    dtype=torch.float32,
)


# --------------------------------------------------
# Compare FP32 and INT8 predictions
# --------------------------------------------------

with torch.no_grad():

    fp32_output = fp32_model(
        example_input
    )

    int8_output = int8_model(
        example_input
    )


print("\nFP32 output:")
print(fp32_output)

print("\nINT8 output:")
print(int8_output)


difference = torch.max(
    torch.abs(
        fp32_output
        - int8_output
    )
).item()


print(
    "\nPrediction difference:",
    difference
)


# --------------------------------------------------
# Export quantized model
# --------------------------------------------------

print(
    "\nExporting INT8 model..."
)

scripted_int8 = torch.jit.script(
    int8_model
)

scripted_int8.save(
    str(INT8_EDGE_PATH)
)

print(
    f"Saved INT8 model to:\n"
    f"{INT8_EDGE_PATH}"
)


# --------------------------------------------------
# Reload exported INT8 model
# --------------------------------------------------

print(
    "\nReloading exported INT8 model..."
)

loaded_int8 = torch.jit.load(
    str(INT8_EDGE_PATH),
    map_location="cpu",
)

loaded_int8.eval()


with torch.no_grad():

    reloaded_output = loaded_int8(
        example_input
    )


reload_difference = torch.max(
    torch.abs(
        int8_output
        - reloaded_output
    )
).item()


print(
    "\nINT8 export/reload difference:",
    reload_difference
)


# --------------------------------------------------
# Compare deployment file sizes
# --------------------------------------------------

fp32_size = (
    FP32_EDGE_PATH.stat().st_size
)

int8_size = (
    INT8_EDGE_PATH.stat().st_size
)


print("\nDeployment file sizes")
print("-" * 60)

print(
    f"FP32 TorchScript: "
    f"{fp32_size:,} bytes "
    f"({fp32_size / 1024:.2f} KB)"
)

print(
    f"INT8 TorchScript: "
    f"{int8_size:,} bytes "
    f"({int8_size / 1024:.2f} KB)"
)


reduction = (
    1
    - (
        int8_size
        / fp32_size
    )
) * 100


print(
    f"File-size reduction: "
    f"{reduction:.2f}%"
)


# --------------------------------------------------
# Small CPU latency check
# --------------------------------------------------

print("\nRunning preliminary CPU timing...")

warmup_runs = 50
timed_runs = 500


with torch.no_grad():

    for _ in range(warmup_runs):

        fp32_model(
            example_input
        )

        loaded_int8(
            example_input
        )


start = time.perf_counter()

with torch.no_grad():

    for _ in range(timed_runs):

        fp32_model(
            example_input
        )

fp32_time = (
    time.perf_counter()
    - start
)


start = time.perf_counter()

with torch.no_grad():

    for _ in range(timed_runs):

        loaded_int8(
            example_input
        )

int8_time = (
    time.perf_counter()
    - start
)


fp32_latency_ms = (
    fp32_time
    / timed_runs
    * 1000
)

int8_latency_ms = (
    int8_time
    / timed_runs
    * 1000
)


print(
    f"FP32 mean latency: "
    f"{fp32_latency_ms:.4f} ms"
)

print(
    f"INT8 mean latency: "
    f"{int8_latency_ms:.4f} ms"
)


# --------------------------------------------------
# Final status
# --------------------------------------------------

print("\n" + "=" * 60)

if reload_difference < 1e-6:

    print(
        "SUCCESS: INT8 model created, "
        "exported and reloaded."
    )

else:

    print(
        "WARNING: Exported INT8 model "
        "does not exactly reproduce "
        "the in-memory INT8 model."
    )

print("=" * 60)
