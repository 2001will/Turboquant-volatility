
from pathlib import Path
import sys
import time
import platform
import csv
import gc
import hashlib

import numpy as np
import torch
import torch.nn as nn
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from export_turboquant_4bit import load_packed_model
from export_turboquant_4bit_direct import load_direct_model

EDGE = ROOT / "edge_models"
RESULTS = ROOT / "results" / "edge_benchmarks"
RESULTS.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)

WARMUPS = 100
REPEATS = 5
RUNS_PER_REPEAT = 1000


class VolatilityLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
        )
        self.output_layer = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.output_layer(output[:, -1, :])


MODEL_FILES = {
    "FP32": EDGE / "lstm_fp32_torchscript.pt",
    "INT8": EDGE / "lstm_int8_torchscript.pt",
    "4bit_Direct": EDGE / "lstm_4bit_direct_packed.bin",
    "4bit_FWHT": EDGE / "lstm_4bit_fwht_packed.bin",
}


def load_model(name, path):
    if name in ("FP32", "INT8"):
        model = torch.jit.load(str(path), map_location="cpu")
    else:
        state = (
            load_direct_model(path)
            if name == "4bit_Direct"
            else load_packed_model(path)
        )
        model = VolatilityLSTM()
        model.load_state_dict(state, strict=True)

    model.eval()
    return model


def benchmark_model(name, path, test_inputs, targets):
    gc.collect()
    process = psutil.Process()

    ram_before = process.memory_info().rss

    start = time.perf_counter()
    model = load_model(name, path)
    loading_ms = (time.perf_counter() - start) * 1000

    ram_after_load = process.memory_info().rss

    # Accuracy check using all 109 test sequences.
    with torch.inference_mode():
        predictions = model(test_inputs).numpy().reshape(-1)

    actual = targets.reshape(-1)
    rmse = float(np.sqrt(np.mean((actual - predictions) ** 2)))
    mae = float(np.mean(np.abs(actual - predictions)))

    # Benchmark one prediction at a time, batch size 1.
    latencies = []
    sample_count = len(test_inputs)

    with torch.inference_mode():
        for i in range(WARMUPS):
            model(test_inputs[i % sample_count:i % sample_count + 1])

        for repeat in range(REPEATS):
            repeat_latencies = []

            for i in range(RUNS_PER_REPEAT):
                sample_index = i % sample_count
                sample = test_inputs[
                    sample_index:sample_index + 1
                ]

                t0 = time.perf_counter()
                model(sample)
                t1 = time.perf_counter()

                repeat_latencies.append((t1 - t0) * 1000)

            latencies.extend(repeat_latencies)
            print(f"  Repeat {repeat + 1}/{REPEATS} completed")

    latencies = np.asarray(latencies)

    ram_after = process.memory_info().rss

    result = {
        "Model": name,
        "Storage_Bytes": path.stat().st_size,
        "Load_ms": round(loading_ms, 4),
        "Mean_Latency_ms": round(float(latencies.mean()), 6),
        "Median_Latency_ms": round(float(np.median(latencies)), 6),
        "P95_Latency_ms": round(float(np.percentile(latencies, 95)), 6),
        "Throughput_predictions_per_sec": round(
            1000 / float(latencies.mean()), 2
        ),
        "RAM_Before_MB": round(ram_before / 1024**2, 3),
        "RAM_After_Load_MB": round(ram_after_load / 1024**2, 3),
        "RAM_After_Benchmark_MB": round(ram_after / 1024**2, 3),
        "RMSE_Scaled": round(rmse, 10),
        "MAE_Scaled": round(mae, 10),
    }

    del model
    gc.collect()

    return result


def main():
    print("=" * 70)
    print("TURBOQUANT UNIFIED EDGE BENCHMARK")
    print("=" * 70)

    print("System:", platform.platform())
    print("PyTorch:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())

    input_path = EDGE / "lstm_test_inputs.npy"

    checksum = hashlib.sha256(
        input_path.read_bytes()
    ).hexdigest()

    print("Input SHA256:", checksum)

    inputs = np.load(input_path)
    targets = np.load(
        EDGE / "lstm_test_targets_scaled.npy"
    )

    assert inputs.shape == (109, 14, 5)
    assert targets.shape == (109, 1)

    test_inputs = torch.from_numpy(inputs).float()

    results = []

    for name, path in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(path)

        print(f"\nBenchmarking {name}...")
        result = benchmark_model(
            name, path, test_inputs, targets
        )
        results.append(result)

        print(
            f"  Mean latency: "
            f"{result['Mean_Latency_ms']:.6f} ms"
        )
        print(
            f"  Load time: {result['Load_ms']:.4f} ms"
        )

    output = RESULTS / (
        "lstm_unified_" +
        platform.system().lower() +
        "_benchmark.csv"
    )

    with open(output, "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    for row in results:
        print(
            f"{row['Model']:<14} "
            f"Size={row['Storage_Bytes']:>7} B  "
            f"Load={row['Load_ms']:>9.3f} ms  "
            f"Latency={row['Mean_Latency_ms']:>9.5f} ms  "
            f"RMSE(scaled)={row['RMSE_Scaled']:.7f}"
        )

    print("\nSaved:", output)
    print(
        "\nNote: 4-bit models are reconstructed to FP32 "
        "before inference."
    )


if __name__ == "__main__":
    main()

