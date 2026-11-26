
from pathlib import Path
import csv
import gc
import os
import platform
import statistics
import time

import psutil
import torch


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "edge_models"
RESULTS_DIR = ROOT / "results" / "edge_benchmarks"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "FP32": MODEL_DIR / "lstm_fp32_torchscript.pt",
    "INT8": MODEL_DIR / "lstm_int8_torchscript.pt",
}

SEQUENCE_LENGTH = 14
NUM_FEATURES = 5
BATCH_SIZE = 1

WARMUP_RUNS = 100
TIMED_RUNS = 1000
REPEATS = 5

CPU_THREADS = 1

torch.set_num_threads(CPU_THREADS)
torch.manual_seed(42)

process = psutil.Process(os.getpid())

# Fixed input for both models
test_input = torch.randn(
    BATCH_SIZE,
    SEQUENCE_LENGTH,
    NUM_FEATURES,
    dtype=torch.float32,
)


# ============================================================
# BENCHMARK FUNCTION
# ============================================================

def benchmark_model(name, model_path):

    print(f"\nBenchmarking {name}...")
    print("-" * 55)

    gc.collect()

    model = torch.jit.load(
        str(model_path),
        map_location="cpu",
    )
    model.eval()

    # Warm-up
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(test_input)

    # CPU usage and memory samples are process-level measurements.
    # They include Python and runtime overhead.
    memory_before_mb = process.memory_info().rss / (1024 ** 2)

    all_latencies = []
    cpu_samples = []
    memory_samples = []

    with torch.inference_mode():

        for repeat in range(REPEATS):

            gc.collect()

            cpu_before = process.cpu_times()
            wall_start = time.perf_counter()

            for _ in range(TIMED_RUNS):

                start = time.perf_counter()

                model(test_input)

                end = time.perf_counter()

                all_latencies.append(
                    (end - start) * 1000
                )

            wall_elapsed = time.perf_counter() - wall_start
            cpu_after = process.cpu_times()

            cpu_seconds = (
                cpu_after.user + cpu_after.system
                - cpu_before.user - cpu_before.system
            )

            cpu_percent = (
                100 * cpu_seconds / wall_elapsed
                if wall_elapsed > 0 else 0
            )

            cpu_samples.append(cpu_percent)

            memory_samples.append(
                process.memory_info().rss / (1024 ** 2)
            )

            print(
                f"Repeat {repeat + 1}/{REPEATS} completed"
            )

    mean_latency = statistics.mean(all_latencies)
    median_latency = statistics.median(all_latencies)
    p95_latency = sorted(all_latencies)[
        int(0.95 * (len(all_latencies) - 1))
    ]

    throughput = 1000 / mean_latency

    return {
        "Device": platform.platform(),
        "Model": name,
        "File_Size_KB": round(
            model_path.stat().st_size / 1024, 3
        ),
        "Mean_Latency_ms": round(mean_latency, 6),
        "Median_Latency_ms": round(median_latency, 6),
        "P95_Latency_ms": round(p95_latency, 6),
        "Throughput_predictions_per_sec": round(
            throughput, 2
        ),
        "Process_RAM_Before_MB": round(
            memory_before_mb, 3
        ),
        "Process_RAM_After_MB": round(
            max(memory_samples), 3
        ),
        "Process_CPU_Percent": round(
            statistics.mean(cpu_samples), 2
        ),
        "CPU_Threads": CPU_THREADS,
        "Batch_Size": BATCH_SIZE,
        "Total_Inferences": TIMED_RUNS * REPEATS,
    }


# ============================================================
# RUN BENCHMARKS
# ============================================================

def main():

    print("=" * 65)
    print("TURBOQUANT EDGE DEPLOYMENT BENCHMARK")
    print("=" * 65)

    print(f"System: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CPU threads: {CPU_THREADS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Warm-up runs: {WARMUP_RUNS}")
    print(f"Timed runs per repeat: {TIMED_RUNS}")
    print(f"Repeats: {REPEATS}")

    results = []

    for name, path in MODELS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Missing model: {path}"
            )

        result = benchmark_model(name, path)
        results.append(result)

    # Save results
    output_path = (
        RESULTS_DIR / "lstm_mac_benchmark.csv"
    )

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("BENCHMARK RESULTS")
    print("=" * 65)

    for result in results:

        print(f"\n{result['Model']}")
        print(
            f"  File size: {result['File_Size_KB']} KB"
        )
        print(
            f"  Mean latency: "
            f"{result['Mean_Latency_ms']} ms"
        )
        print(
            f"  Median latency: "
            f"{result['Median_Latency_ms']} ms"
        )
        print(
            f"  P95 latency: "
            f"{result['P95_Latency_ms']} ms"
        )
        print(
            f"  Throughput: "
            f"{result['Throughput_predictions_per_sec']} "
            f"predictions/sec"
        )
        print(
            f"  Process RAM: "
            f"{result['Process_RAM_After_MB']} MB"
        )
        print(
            f"  Process CPU: "
            f"{result['Process_CPU_Percent']}%"
        )

    print(f"\nSaved results to: {output_path}")
    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()

