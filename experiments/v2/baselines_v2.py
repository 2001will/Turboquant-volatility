"""
Stronger quantization baselines (review points M2, M3 and part of M4).

    python experiments/v2/baselines_v2.py

Question: does rotation still help when the direct quantizer is made as
good as standard practice allows? Every trained model (per-coin and
pooled) is re-quantized with 8 methods at 4, 3 and 2 bits:

  Direct           absmax round-to-nearest, 128-weight blocks (as in the paper)
  Clip             + MSE-optimal clipping of each block's scale
  AsymClip         asymmetric grid using all 2^b levels (4 levels at 2 bits)
                   + MSE-optimal clipping (2 floats per block: scale, offset)
  Clip_B32         Clip with 32-weight blocks (4x more scales)
  RFWHT            randomized FWHT + absmax (as in the paper)
  RFWHT_Clip       randomized FWHT + clipping
  RFWHT_AsymClip   randomized FWHT + asymmetric grid + clipping
  RFWHT_Clip_B32   randomized FWHT + clipping, 32-weight blocks

For each model version it records:
  QLIKE / RMSE / MAE      as evaluated in the paper (FP32 smearing factor)
  QLIKE_cal               after a QLIKE-optimal scale fitted on VALIDATION data
                          (applied to FP32 too)                    -> point M3
  LogMSE                  symmetric loss: mean (ln forecast - ln RV)^2 -> point M3
  ..._Normal / ..._Stress the same QLIKEs on normal and stress days
  Payload_Bytes           packed codes + scales (+ offsets) + FP32 biases,
                          no file header (fair across methods)   -> point M8

Nothing existing is changed. Results go to experiments/v2/results_baselines/.
Runs a NumPy LSTM that matches PyTorch exactly (checked in preact_v2.py).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from scipy import stats

import quantizer_v2 as qz
from config_v2 import BIT_WIDTHS, COINS, FOLDS, ROOT, SEEDS
from data_v2 import Standardizer, make_fold_data
from preact_v2 import lstm_forward
from stats_v2 import holm, paired_comparison, qlike_series

BASE = ROOT / "experiments" / "v2"
OUT = BASE / "results_baselines"
VARIANTS = {"percoin": "outputs", "pooled": "outputs_pooled"}
CLIP_GRID = np.round(np.arange(0.30, 1.0001, 0.025), 3)

METHODS = {   # name: (rotate, asymmetric, clip, block)
    "Direct":         (False, False, False, 128),
    "Clip":           (False, False, True, 128),
    "AsymClip":       (False, True, True, 128),
    "Clip_B32":       (False, False, True, 32),
    "RFWHT":          (True, False, False, 128),
    "RFWHT_Clip":     (True, False, True, 128),
    "RFWHT_AsymClip": (True, True, True, 128),
    "RFWHT_Clip_B32": (True, False, True, 32),
}
COMPARISONS = [   # (better candidate, reference) - improvement > 0 = first is better
    ("RFWHT", "Direct"),
    ("Clip", "Direct"),
    ("RFWHT", "Clip"),
    ("RFWHT_Clip", "Clip"),
    ("RFWHT_AsymClip", "AsymClip"),
    ("RFWHT_Clip_B32", "Clip_B32"),
    ("RFWHT_AsymClip", "Clip"),
]


# ------------------------------------------------------------- quantizers
def fwht_rows(X: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform of every row (row length = power of 2)."""
    X = X.astype(np.float64).copy()
    n = X.shape[1]
    h = 1
    while h < n:
        X = X.reshape(X.shape[0], -1, 2 * h)
        a, b = X[:, :, :h].copy(), X[:, :, h:].copy()
        X[:, :, :h], X[:, :, h:] = a + b, a - b
        X = X.reshape(X.shape[0], n)
        h *= 2
    return X / np.sqrt(n)


def quant_sym(V: np.ndarray, bits: int, clip: bool) -> np.ndarray:
    """Symmetric per-row quantization; optional MSE-optimal clipping."""
    qmax = 2 ** (bits - 1) - 1
    peak = np.abs(V).max(axis=1, keepdims=True)
    peak[peak == 0] = 1.0
    alphas = CLIP_GRID if clip else np.array([1.0])
    best, best_err = None, np.full((V.shape[0], 1), np.inf)
    for a in alphas:
        s = a * peak / qmax
        R = np.clip(np.round(V / s), -qmax, qmax) * s
        err = ((R - V) ** 2).sum(axis=1, keepdims=True)
        take = err < best_err
        best = R if best is None else np.where(take, R, best)
        best_err = np.minimum(err, best_err)
    return best


def quant_asym(V: np.ndarray, bits: int) -> np.ndarray:
    """Asymmetric (min/max) grid with all 2^b levels; MSE-optimal shrink of the range."""
    levels = 2 ** bits - 1
    lo0, hi0 = V.min(axis=1, keepdims=True), V.max(axis=1, keepdims=True)
    best, best_err = None, np.full((V.shape[0], 1), np.inf)
    for a in CLIP_GRID:
        lo, hi = a * lo0, a * hi0
        s = (hi - lo) / levels
        s[s == 0] = 1.0
        R = lo + np.clip(np.round((V - lo) / s), 0, levels) * s
        err = ((R - V) ** 2).sum(axis=1, keepdims=True)
        take = err < best_err
        best = R if best is None else np.where(take, R, best)
        best_err = np.minimum(err, best_err)
    return best


def quantize_state(state: dict, method: str, bits: int, seed: int):
    rotate, asym, clip, block = METHODS[method]
    out, payload = {}, 0
    for ti, (name, w) in enumerate(state.items()):
        w = np.asarray(w, dtype=np.float64)
        if w.ndim < 2:
            out[name] = w.astype(np.float32)
            payload += w.size * 4
            continue
        flat = w.reshape(-1)
        L = min(block, flat.size)
        assert flat.size % L == 0 and (L & (L - 1)) == 0, (name, flat.size, L)
        V = flat.reshape(-1, L)
        if rotate:
            D = np.stack([qz.random_signs(seed, ti, bi, L) for bi in range(V.shape[0])])
            V = fwht_rows(V * D)
        R = quant_asym(V, bits) if asym else quant_sym(V, bits, clip)
        if rotate:
            R = fwht_rows(R) * D
        out[name] = R.reshape(w.shape).astype(np.float32)
        payload += int(np.ceil(flat.size * bits / 8)) + V.shape[0] * 4 * (2 if asym else 1)
    if rotate:
        payload += 4                                           # stored sign seed
    return out, payload


# ------------------------------------------------------------- evaluation
def forecasts(state, fd, y_s: Standardizer):
    """Raw log-RV predictions on validation and test windows."""
    val = y_s.inverse(lstm_forward(state, fd["X_val"].astype(np.float64))[0].reshape(-1, 1)).reshape(-1)
    test = y_s.inverse(lstm_forward(state, fd["X_test"].astype(np.float64))[0].reshape(-1, 1)).reshape(-1)
    return val, test


def score(fd, y_s, smear, log_val, log_test) -> dict:
    actual = fd["test_actual_rv"]
    rv_val = np.exp(y_s.inverse(fd["y_val"]).reshape(-1))
    raw = np.exp(log_test) * smear
    c = float(np.sqrt(np.mean(rv_val ** 2 / np.exp(log_val) ** 2)))   # QLIKE-optimal scale
    cal = np.exp(log_test) * c
    stress = fd["test_today_rv"] > fd["stress_threshold"]
    q, qc = qlike_series(actual, raw), qlike_series(actual, cal)
    return {"QLIKE": q.mean(), "QLIKE_cal": qc.mean(),
            "QLIKE_Normal": q[~stress].mean(), "QLIKE_Stress": q[stress].mean() if stress.any() else np.nan,
            "QLIKE_cal_Normal": qc[~stress].mean(),
            "QLIKE_cal_Stress": qc[stress].mean() if stress.any() else np.nan,
            "RMSE": float(np.sqrt(np.mean((actual - raw) ** 2))),
            "MAE": float(np.mean(np.abs(actual - raw))),
            "LogMSE": float(np.mean((np.log(raw) - np.log(actual)) ** 2))}


def run_variant(variant: str, out_dir: str) -> list[dict]:
    rows, done, cache_fd, cache_q = [], 0, {}, {}
    for fold in FOLDS:
        for coin in COINS:
            for seed in SEEDS:
                folder = BASE / out_dir / fold / coin / f"seed_{seed}"
                if not (folder / "model.pth").exists():
                    continue
                if (coin, fold) not in cache_fd:
                    cache_fd[(coin, fold)] = make_fold_data(coin, fold)
                fd = cache_fd[(coin, fold)]
                meta = json.loads((folder / "meta.json").read_text())
                y_s = Standardizer.from_dict(meta["y_scaler"])
                state = {k: v.numpy().astype(np.float64) for k, v in
                         torch.load(folder / "model.pth", map_location="cpu").items()}
                fp_bytes = sum(v.size * 4 for v in state.values())
                lv, lt = forecasts(state, fd, y_s)
                rows.append({"Variant": variant, "Fold": fold, "Coin": coin, "Seed": seed,
                             "Method": "FP32", "Bits": 32, "Payload_Bytes": fp_bytes,
                             **score(fd, y_s, meta["smear"], lv, lt)})
                # pooled: the same network sits in all 5 coin folders -> quantize once
                key = (fold, seed) if variant == "pooled" else (fold, coin, seed)
                for bits in BIT_WIDTHS:
                    for method in METHODS:
                        ck = key + (method, bits)
                        if ck not in cache_q:
                            cache_q[ck] = quantize_state(state, method, bits, seed)
                        qstate, payload = cache_q[ck]
                        lv, lt = forecasts(qstate, fd, y_s)
                        rows.append({"Variant": variant, "Fold": fold, "Coin": coin, "Seed": seed,
                                     "Method": method, "Bits": bits, "Payload_Bytes": payload,
                                     **score(fd, y_s, meta["smear"], lv, lt)})
                if variant == "pooled" and len(cache_q) > 2000:
                    cache_q.clear()
                done += 1
                if done % 20 == 0:
                    print(f"  {variant}: {done} models done", flush=True)
    print(f"{variant}: {done} models evaluated", flush=True)
    return rows


# ------------------------------------------------------------- analysis
def unit_table(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Seed-averaged metric per coin-fold unit, one column per Method_Wb."""
    r = runs.copy()
    r["Version"] = np.where(r.Method == "FP32", "FP32", r.Method + "_W" + r.Bits.astype(str))
    return r.groupby(["Fold", "Coin", "Version"])[metric].mean().unstack("Version")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, out_dir in VARIANTS.items():
        if not (BASE / out_dir).exists():
            print(f"{variant}: no models found, skipping")
            continue
        print(f"{variant}: evaluating {len(METHODS)} methods x {len(BIT_WIDTHS)} bit widths...", flush=True)
        rows += run_variant(variant, out_dir)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "baseline_runs.csv", index=False)

    # Consistency check: FP32, Direct and RFWHT must reproduce evaluate_v2.py exactly.
    for variant, res_dir in [("percoin", "results"), ("pooled", "results_pooled")]:
        path = BASE / res_dir / "run_metrics.csv"
        if not path.exists() or variant not in set(runs.Variant):
            continue
        old = pd.read_csv(path)
        old = old[old.Seed >= 0][["Fold", "Coin", "Seed", "Method", "QLIKE"]]
        new = runs[(runs.Variant == variant) & runs.Method.isin(["FP32", "Direct", "RFWHT"])].copy()
        new["Method"] = np.where(new.Method == "FP32", "FP32", new.Method + "_W" + new.Bits.astype(str))
        m = new.merge(old, on=["Fold", "Coin", "Seed", "Method"], suffixes=("", "_old"))
        gap = float(np.max(np.abs(m.QLIKE - m.QLIKE_old) / m.QLIKE_old)) if len(m) else np.nan
        print(f"check {variant}: {len(m)} versions compared with evaluate_v2.py, "
              f"max relative QLIKE difference {gap:.1e}")
        if len(m) and gap > 1e-4:
            raise SystemExit("Results do not match evaluate_v2.py - stopping.")
    pd.set_option("display.width", 230)
    fmt = lambda v: f"{v:.4g}"

    summary, tests = [], []
    for variant, g in runs.groupby("Variant"):
        tabs = {m: unit_table(g, m) for m in
                ["QLIKE", "QLIKE_cal", "LogMSE", "RMSE", "QLIKE_Stress", "QLIKE_cal_Stress"]}
        fp_payload = g.loc[g.Method == "FP32", "Payload_Bytes"].iloc[0]
        for bits in BIT_WIDTHS:
            for method in METHODS:
                v = f"{method}_W{bits}"
                row = {"Variant": variant, "Bits": bits, "Method": method,
                       "Payload_Bytes": int(g.loc[(g.Method == method) & (g.Bits == bits), "Payload_Bytes"].iloc[0]),
                       "Compression_x": fp_payload / g.loc[(g.Method == method) & (g.Bits == bits), "Payload_Bytes"].iloc[0]}
                for m, t in tabs.items():
                    row[f"{m}_degr_%"] = 100 * (t[v] / t["FP32"] - 1).mean()
                summary.append(row)
            # paired comparisons on coin-fold units
            for metric in ["QLIKE", "QLIKE_cal", "LogMSE", "QLIKE_Stress"]:
                t = tabs[metric]
                block = []
                for a, b in COMPARISONS:
                    va, vb = t[f"{a}_W{bits}"], t[f"{b}_W{bits}"]
                    ok = va.notna() & vb.notna()
                    res = paired_comparison(vb[ok], va[ok])     # improvement > 0 = a better
                    fold_a = va[ok].groupby(level="Fold").mean()
                    fold_b = vb[ok].groupby(level="Fold").mean()
                    block.append({"Variant": variant, "Bits": bits, "Metric": metric,
                                  "Comparison": f"{a} vs {b}", **res,
                                  "Folds_won": f"{int((fold_a < fold_b).sum())}/{len(fold_a)}"})
                for item, p in zip(block, holm([x["Wilcoxon_p"] for x in block])):
                    item["Wilcoxon_p_Holm"] = p
                tests += block

    summary = pd.DataFrame(summary)
    tests = pd.DataFrame(tests)
    summary.to_csv(OUT / "baseline_summary.csv", index=False)
    tests.to_csv(OUT / "baseline_tests.csv", index=False)

    show = ["Variant", "Bits", "Method", "Payload_Bytes", "Compression_x",
            "QLIKE_degr_%", "QLIKE_cal_degr_%", "LogMSE_degr_%", "QLIKE_Stress_degr_%"]
    print("\n=== Degradation vs FP32 (mean over coin-fold units)  ->  baseline_summary.csv")
    print(summary[show].to_string(index=False, float_format=fmt))
    cols = ["Variant", "Bits", "Metric", "Comparison", "Improvement_Percent", "Wins", "Losses",
            "Folds_won", "Wilcoxon_p_Holm"]
    print("\n=== Key comparisons, 2 and 3 bits (Improvement > 0 = first method better)  ->  baseline_tests.csv")
    print(tests[tests.Bits.isin([2, 3])][cols].to_string(index=False, float_format=fmt))
    print("\n(4-bit comparisons are in baseline_tests.csv)")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
