from pathlib import Path

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "lstm_baseline.pth"
EXPORT_DIR = PROJECT_ROOT / "edge_models"

EXPORT_DIR.mkdir(exist_ok=True)

TORCHSCRIPT_PATH = EXPORT_DIR / "lstm_fp32_torchscript.pt"


# --------------------------------------------------
# Model definition
# --------------------------------------------------

class VolatilityLSTM(nn.Module):

    def __init__(
        self,
        input_size=5,
        hidden_size=32,
        num_layers=1,
        dropout=0.0,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )

        self.output_layer = nn.Linear(
            hidden_size,
            1,
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_time_step = output[:, -1, :]

        prediction = self.output_layer(
            last_time_step
        )

        return prediction


# --------------------------------------------------
# Load original model
# --------------------------------------------------

print("\nLoading original FP32 LSTM...")

model = VolatilityLSTM()

state_dict = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True,
)

model.load_state_dict(state_dict)

model.eval()

print("Model loaded successfully.")


# --------------------------------------------------
# Create example edge input
# --------------------------------------------------

# Shape:
# batch = 1
# sequence length = 14
# features = 5

example_input = torch.randn(
    1,
    14,
    5,
    dtype=torch.float32,
)


# --------------------------------------------------
# Run original model
# --------------------------------------------------

with torch.no_grad():

    original_output = model(
        example_input
    )


print("\nOriginal PyTorch output:")
print(original_output)


# --------------------------------------------------
# Export using TorchScript
# --------------------------------------------------

print("\nExporting TorchScript model...")

traced_model = torch.jit.trace(
    model,
    example_input,
)

traced_model.save(
    str(TORCHSCRIPT_PATH)
)

print(
    f"Saved to:\n{TORCHSCRIPT_PATH}"
)


# --------------------------------------------------
# Reload exported model
# --------------------------------------------------

print("\nReloading exported model...")

edge_model = torch.jit.load(
    str(TORCHSCRIPT_PATH),
    map_location="cpu",
)

edge_model.eval()


# --------------------------------------------------
# Verify exported output
# --------------------------------------------------

with torch.no_grad():

    exported_output = edge_model(
        example_input
    )


print("\nExported model output:")
print(exported_output)


difference = torch.max(
    torch.abs(
        original_output
        - exported_output
    )
).item()


print(
    "\nMaximum output difference:",
    difference
)


# --------------------------------------------------
# Final validation
# --------------------------------------------------

if difference < 1e-6:

    print(
        "\nSUCCESS:"
        "\nThe exported model matches "
        "the original FP32 model."
    )

else:

    print(
        "\nWARNING:"
        "\nThe exported model does not "
        "perfectly match the original."
    )


# --------------------------------------------------
# File size
# --------------------------------------------------

size_bytes = TORCHSCRIPT_PATH.stat().st_size

size_kb = size_bytes / 1024


print(
    f"\nExported model size: "
    f"{size_bytes:,} bytes "
    f"({size_kb:.2f} KB)"
)


print(
    "\nFP32 edge export completed."
)
