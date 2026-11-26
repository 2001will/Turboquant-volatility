"""
Edge benchmark (Section 5.8). Run this ON THE RASPBERRY PI 5
(you can also run it on the Mac for comparison).

    TQ_VARIANT=pooled python experiments/v2/bench_pi_v2.py

Default: pooled models, Fold_4, BTC-USD test inputs, 5 seeds, 3 repeats.
Each (seed, version, repeat) runs in a FRESH Python process, so timings
and memory are not affected by earlier runs.

Measured for FP32 and the 9 quantized versions:
  File_Bytes       size on disk
  Read_ms          reading the file into memory
  Decode_ms        FP32: torch.load; quantized: unpack codes + scales,
                   inverse FWHT (rotated versions) -> float32 weights
  Build_ms         creating the PyTorch model with those weights
  Load_ms          Read + Decode + Build (time until the model is ready)
  Torch_us         one forecast (batch of 1) with PyTorch, median, microseconds
  Numpy_us         one forecast with a plain NumPy LSTM (no PyTorch needed)
  Peak_RSS_MB      peak memory of the whole Python process
  Max_abs_diff     |PyTorch - NumPy| forecast difference (sanity check)
Also logged: CPU temperature before each run and the throttling flag.

Tip: set the fan to full speed first:   pinctrl FAN_PWM op dl
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from config_v2 import BIT_WIDTHS, METHODS, RESULTS_V2, VARIANT

VERSIONS = ["FP32"] + [f"{m}_W{b}" for b in BIT_WIDTHS for m in METHODS]


def vcgencmd(*args) -> str:
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:
        return ""


def cpu_temp() -> float:
    out = vcgencmd("measure_temp")          # temp=52.3'C
    try:
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        return float("nan")


def measure_one(fold, coin, seed, version, runs, numpy_runs) -> dict:
    t_import = time.perf_counter()
    import torch

    import quantizer_v2 as qz
    from data_v2 import make_fold_data
    from preact_v2 import lstm_forward
    from train_v2 import VolatilityLSTM, run_dir
    import_s = time.perf_counter() - t_import

    torch.set_num_threads(1)
    folder = run_dir(fold, coin, seed)
    X = make_fold_data(coin, fold)["X_test"][:1].astype(np.float32)
    path = folder / ("model.pth" if version == "FP32" else f"quantized/{version}.tqv2")

    t0 = time.perf_counter()
    raw = path.read_bytes()
    t1 = time.perf_counter()
    if version == "FP32":
        tensors = torch.load(io.BytesIO(raw), map_location="cpu")
    else:
        tensors = {k: torch.from_numpy(v) for k, v in qz.dequantize(raw).items()}
    t2 = time.perf_counter()
    model = VolatilityLSTM()
    model.load_state_dict(tensors)
    model.eval()
    t3 = time.perf_counter()

    x = torch.from_numpy(X)
    times = []
    with torch.inference_mode():
        for _ in range(50):
            model(x)
        for _ in range(runs):
            s = time.perf_counter()
            y_torch = model(x)
            times.append(time.perf_counter() - s)

    np_state = {k: v.detach().numpy().astype(np.float32) for k, v in tensors.items()}
    for _ in range(10):
        lstm_forward(np_state, X)
    np_times = []
    for _ in range(numpy_runs):
        s = time.perf_counter()
        y_np = lstm_forward(np_state, X)[0]
        np_times.append(time.perf_counter() - s)

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 1024 if platform.system() == "Linux" else peak / 1024 ** 2
    return {"Version": version, "Seed": seed, "File_Bytes": len(raw),
            "Read_ms": 1e3 * (t1 - t0), "Decode_ms": 1e3 * (t2 - t1),
            "Build_ms": 1e3 * (t3 - t2), "Load_ms": 1e3 * (t3 - t0),
            "Torch_us": 1e6 * float(np.median(times)),
            "Torch_p95_us": 1e6 * float(np.percentile(times, 95)),
            "Numpy_us": 1e6 * float(np.median(np_times)),
            "Peak_RSS_MB": peak_mb,
            "Max_abs_diff": float(np.max(np.abs(y_torch.numpy().reshape(-1) - y_np))),
            "Import_s": import_s}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold", default="Fold_4")
    p.add_argument("--coin", default="BTC-USD")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 123, 202, 303])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--runs", type=int, default=2000, help="PyTorch timing runs per process")
    p.add_argument("--numpy-runs", type=int, default=500)
    p.add_argument("--single", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.single:  # child process
        print(json.dumps(measure_one(a.fold, a.coin, a.seed, a.single, a.runs, a.numpy_runs)))
        return

    machine = f"{platform.node()} | {platform.machine()} | {platform.platform()}"
    print(f"Machine: {machine}")
    print(f"Variant: {VARIANT}, {a.fold}, {a.coin}, seeds {a.seeds}, {a.repeats} repeats")
    throttled_start = vcgencmd("get_throttled")
    if throttled_start:
        print(f"Throttling flag at start: {throttled_start}   CPU {cpu_temp():.1f} C")

    rows, total = [], a.repeats * len(a.seeds) * len(VERSIONS)
    done = 0
    for repeat in range(1, a.repeats + 1):
        for seed in a.seeds:
            for version in VERSIONS:
                temp = cpu_temp()
                out = subprocess.run(
                    [sys.executable, __file__, "--fold", a.fold, "--coin", a.coin,
                     "--seed", str(seed), "--runs", str(a.runs),
                     "--numpy-runs", str(a.numpy_runs), "--single", version],
                    capture_output=True, text=True)
                if out.returncode != 0:
                    print(out.stderr[-2000:])
                    raise SystemExit(f"Run failed for seed {seed}, {version}")
                row = json.loads(out.stdout.strip().splitlines()[-1])
                row.update(Repeat=repeat, CPU_temp_C=temp)
                rows.append(row)
                done += 1
                print(f"[{done}/{total}] seed {seed} {version:9s} load {row['Load_ms']:.2f} ms  "
                      f"torch {row['Torch_us']:.0f} us  numpy {row['Numpy_us']:.0f} us  "
                      f"{row['File_Bytes']} B", flush=True)

    throttled_end = vcgencmd("get_throttled")
    df = pd.DataFrame(rows)
    df["Machine"], df["Variant"] = machine, VARIANT
    df["Throttled_start"], df["Throttled_end"] = throttled_start, throttled_end

    tag = f"{platform.node()}_{VARIANT}_{a.coin}_{a.fold}"
    RESULTS_V2.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_V2 / f"edge_raw_{tag}.csv", index=False)
    cols = ["File_Bytes", "Read_ms", "Decode_ms", "Build_ms", "Load_ms",
            "Torch_us", "Torch_p95_us", "Numpy_us", "Peak_RSS_MB", "Max_abs_diff"]
    summary = df.groupby("Version", sort=False)[cols].median().reset_index()
    fp = summary.set_index("Version").loc["FP32"]
    summary["Compression_x"] = fp["File_Bytes"] / summary["File_Bytes"]
    summary.to_csv(RESULTS_V2 / f"edge_summary_{tag}.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\n=== Medians over {len(a.seeds)} seeds x {a.repeats} repeats  ->  edge_summary_{tag}.csv")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if throttled_end:
        ok = throttled_end.endswith("0x0")
        print(f"\nThrottling flag at end: {throttled_end}  "
              f"({'OK, no throttling' if ok else 'WARNING: throttling or under-voltage occurred'})")
        print(f"CPU temperature range during runs: {df.CPU_temp_C.min():.1f}-{df.CPU_temp_C.max():.1f} C")
    print(f"Max |PyTorch - NumPy| difference: {df.Max_abs_diff.max():.2e}")
    print(f"Saved to {RESULTS_V2}")


if __name__ == "__main__":
    main()
