"""
GPTQ baseline (reviewer point: "no error-compensating post-training quantizer").

    python experiments/v2/gptq_v2.py

Run baselines_v2.py first: results are compared with its baseline_runs.csv.

GPTQ (Frantar et al., 2023) quantizes a weight matrix one input column at a
time and spreads each column's rounding error over the columns not yet
quantized, weighted by the inverse Hessian H = X^T X of that layer's inputs.
For the LSTM the inputs are:
    weight_ih  <- x_t           (all 14 steps of the calibration windows)
    weight_hh  <- h_{t-1}       (from the full-precision model)
    output     <- final h_T
Calibration uses up to 1,024 TRAINING windows of the same fold (no test
data). The storage format is unchanged: the same 128-weight blocks and the
same scales as Direct / Clip / AsymClip, chosen from the original weights,
so payload sizes are identical. Three versions:
    GPTQ            absmax scales            (same file size as Direct)
    GPTQ_Clip       MSE-optimal clipped scales (same as Clip)
    GPTQ_AsymClip   asymmetric clipped grid  (same as AsymClip)
Biases stay FP32. With an identity Hessian GPTQ reduces to plain rounding;
the script checks that this reproduces Direct, Clip and AsymClip exactly.

Nothing existing is changed. Results go to experiments/v2/results_gptq/.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

import baselines_v2 as bl
from config_v2 import BIT_WIDTHS, COINS, FOLDS, SEEDS
from data_v2 import Standardizer, make_fold_data
from preact_v2 import lstm_forward
from stats_v2 import holm, paired_comparison

BASE = bl.BASE
OUT = BASE / "results_gptq"
N_CALIB = 1024
DAMP = 0.01
GPTQ_METHODS = {"GPTQ": ("Direct", False, False),          # name: (same grid as, asym, clip)
                "GPTQ_Clip": ("Clip", False, True),
                "GPTQ_AsymClip": ("AsymClip", True, True)}
SHOW = ["Direct", "Clip", "AsymClip", "RFWHT", "RFWHT_Clip", "RFWHT_AsymClip", *GPTQ_METHODS]
COMPARE = [("GPTQ", "Direct"), ("GPTQ_Clip", "Clip"), ("GPTQ_AsymClip", "AsymClip"),
           ("RFWHT_AsymClip", "GPTQ_AsymClip"), ("RFWHT_Clip", "GPTQ_Clip"),
           ("RFWHT_AsymClip", "GPTQ_Clip")]
METRICS = ["QLIKE", "QLIKE_cal", "LogMSE", "QLIKE_Stress"]


# ------------------------------------------------------------- grids
def block_grid(V: np.ndarray, bits: int, asym: bool, clip: bool):
    """Per-block (lo, s) chosen exactly as baselines_v2.quant_sym / quant_asym do."""
    best_err = np.full((V.shape[0], 1), np.inf)
    lo_b, s_b = np.zeros((V.shape[0], 1)), np.ones((V.shape[0], 1))
    if asym:
        levels = 2 ** bits - 1
        lo0, hi0 = V.min(axis=1, keepdims=True), V.max(axis=1, keepdims=True)
        for a in bl.CLIP_GRID:
            lo, hi = a * lo0, a * hi0
            s = (hi - lo) / levels
            s[s == 0] = 1.0
            R = lo + np.clip(np.round((V - lo) / s), 0, levels) * s
            err = ((R - V) ** 2).sum(axis=1, keepdims=True)
            take = err < best_err
            lo_b, s_b = np.where(take, lo, lo_b), np.where(take, s, s_b)
            best_err = np.minimum(err, best_err)
    else:
        qmax = 2 ** (bits - 1) - 1
        peak = np.abs(V).max(axis=1, keepdims=True)
        peak[peak == 0] = 1.0
        for a in (bl.CLIP_GRID if clip else np.array([1.0])):
            s = a * peak / qmax
            R = np.clip(np.round(V / s), -qmax, qmax) * s
            err = ((R - V) ** 2).sum(axis=1, keepdims=True)
            take = err < best_err
            s_b = np.where(take, s, s_b)
            best_err = np.minimum(err, best_err)
    return lo_b, s_b


def element_grid(w: np.ndarray, bits: int, asym: bool, clip: bool, block: int = 128):
    flat = w.reshape(-1)
    L = min(block, flat.size)
    lo_b, s_b = block_grid(flat.reshape(-1, L), bits, asym, clip)
    LO = np.repeat(lo_b[:, 0], L).reshape(w.shape)
    S = np.repeat(s_b[:, 0], L).reshape(w.shape)
    return LO, S


def round_col(w, lo, s, bits, asym):
    if asym:
        levels = 2 ** bits - 1
        return lo + np.clip(np.round((w - lo) / s), 0, levels) * s
    qmax = 2 ** (bits - 1) - 1
    return np.clip(np.round(w / s), -qmax, qmax) * s


# ------------------------------------------------------------- GPTQ
def gptq_matrix(W: np.ndarray, Hm: np.ndarray, bits: int, asym: bool, clip: bool) -> np.ndarray:
    LO, S = element_grid(W, bits, asym, clip)          # grid fixed from the original weights
    W = W.astype(np.float64).copy()
    Hm = Hm.astype(np.float64).copy()
    d = np.diag(Hm).copy()
    d[d == 0] = 1.0
    np.fill_diagonal(Hm, d)
    Hm += DAMP * d.mean() * np.eye(len(d))
    U = np.linalg.cholesky(np.linalg.inv(Hm)).T          # upper factor of H^-1
    Q = np.zeros_like(W)
    for j in range(W.shape[1]):
        q = round_col(W[:, j], LO[:, j], S[:, j], bits, asym)
        Q[:, j] = q
        err = (W[:, j] - q) / U[j, j]
        W[:, j + 1:] -= np.outer(err, U[j, j + 1:])
    return Q


def hessians(state: dict, X: np.ndarray) -> dict:
    _, _, hs, h_last = lstm_forward(state, X)
    x_all = X.reshape(-1, X.shape[2])
    h_all = np.concatenate(hs, axis=0)
    return {"lstm.weight_ih_l0": x_all.T @ x_all / len(x_all),
            "lstm.weight_hh_l0": h_all.T @ h_all / len(h_all),
            "output_layer.weight": h_last.T @ h_last / len(h_last)}


def quantize_gptq(state: dict, method: str, bits: int, Hs: dict) -> dict:
    _, asym, clip = GPTQ_METHODS[method]
    out = {}
    for name, w in state.items():
        w = np.asarray(w, dtype=np.float64)
        out[name] = (w if w.ndim < 2 else gptq_matrix(w, Hs[name], bits, asym, clip)).astype(np.float32)
    return out


def calib_windows(fds: list, seed: int) -> np.ndarray:
    X = np.concatenate([fd["X_train"] for fd in fds]).astype(np.float64)
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), min(N_CALIB, len(X)), replace=False)]


# ------------------------------------------------------------- evaluation
def run_variant(variant: str, out_dir: str, checked: list) -> list[dict]:
    rows, done, cache_fd, cache_q = [], 0, {}, {}
    for fold in FOLDS:
        for coin in COINS:
            for seed in SEEDS:
                folder = BASE / out_dir / fold / coin / f"seed_{seed}"
                if not (folder / "model.pth").exists():
                    continue
                for c in (COINS if variant == "pooled" else [coin]):
                    if (c, fold) not in cache_fd:
                        cache_fd[(c, fold)] = make_fold_data(c, fold)
                fd = cache_fd[(coin, fold)]
                meta = json.loads((folder / "meta.json").read_text())
                y_s = Standardizer.from_dict(meta["y_scaler"])
                state = {k: v.numpy().astype(np.float64) for k, v in
                         torch.load(folder / "model.pth", map_location="cpu").items()}
                key = (fold, seed) if variant == "pooled" else (fold, coin, seed)
                if key not in cache_q:
                    cache_q.clear() if variant == "percoin" else None
                    calib = [cache_fd[(c, fold)] for c in (COINS if variant == "pooled" else [coin])]
                    Hs = hessians(state, calib_windows(calib, seed))
                    if not checked:   # identity Hessian must reproduce plain rounding exactly
                        eye = {k: np.eye(v.shape[0]) for k, v in Hs.items()}
                        for m, (ref, _, _) in GPTQ_METHODS.items():
                            for bits in BIT_WIDTHS:
                                a = quantize_gptq(state, m, bits, eye)
                                b = bl.quantize_state(state, ref, bits, seed)[0]
                                diff = max(float(np.max(np.abs(a[k] - b[k]))) for k in a)
                                checked.append(diff)
                        print(f"check: identity-Hessian GPTQ vs Direct/Clip/AsymClip, "
                              f"max weight difference {max(checked):.1e}")
                        if max(checked) > 1e-6:
                            raise SystemExit("GPTQ grid does not match baselines_v2.py - stopping.")
                    cache_q[key] = {(m, b): quantize_gptq(state, m, b, Hs)
                                    for m in GPTQ_METHODS for b in BIT_WIDTHS}
                for (m, bits), qs in cache_q[key].items():
                    lv, lt = bl.forecasts(qs, fd, y_s)
                    rows.append({"Variant": variant, "Fold": fold, "Coin": coin, "Seed": seed,
                                 "Method": m, "Bits": bits,
                                 **bl.score(fd, y_s, meta["smear"], lv, lt)})
                if variant == "pooled" and len(cache_q) > 200:
                    cache_q.clear()
                done += 1
                if done % 20 == 0:
                    print(f"  {variant}: {done} models done", flush=True)
    print(f"{variant}: {done} models quantized with GPTQ", flush=True)
    return rows


def analyse(runs: pd.DataFrame) -> None:
    summary, tests = [], []
    for variant, g in runs.groupby("Variant"):
        g = g.copy()
        g["Version"] = np.where(g.Method == "FP32", "FP32", g.Method + "_W" + g.Bits.astype(str))
        tabs = {m: g.groupby(["Fold", "Coin", "Version"])[m].mean().unstack("Version") for m in METRICS}
        for bits in BIT_WIDTHS:
            for method in SHOW:
                v = f"{method}_W{bits}"
                summary.append({"Variant": variant, "Bits": bits, "Method": method,
                                **{f"{m}_degr_%": 100 * (t[v] / t["FP32"] - 1).mean()
                                   for m, t in tabs.items()}})
            for metric in METRICS:
                t, block = tabs[metric], []
                for a, b in COMPARE:
                    res = paired_comparison(t[f"{b}_W{bits}"], t[f"{a}_W{bits}"])
                    fa = t[f"{a}_W{bits}"].groupby(level="Fold").mean()
                    fb = t[f"{b}_W{bits}"].groupby(level="Fold").mean()
                    block.append({"Variant": variant, "Bits": bits, "Metric": metric,
                                  "Comparison": f"{a} vs {b}", **res,
                                  "Folds_won": f"{int((fa < fb).sum())}/{len(fa)}"})
                for item, p in zip(block, holm([x["Wilcoxon_p"] for x in block])):
                    item["Wilcoxon_p_Holm"] = p
                tests += block
    summary, tests = pd.DataFrame(summary), pd.DataFrame(tests)
    summary.to_csv(OUT / "gptq_summary.csv", index=False)
    tests.to_csv(OUT / "gptq_tests.csv", index=False)

    pd.set_option("display.width", 230)
    fmt = lambda v: f"{v:.4g}"
    print("\n=== QLIKE degradation vs FP32 (%), mean over coin-fold units  ->  gptq_summary.csv")
    print(summary.pivot_table(index=["Variant", "Method"], columns="Bits",
                              values="QLIKE_degr_%").reindex(SHOW, level=1).round(2).to_string())
    print("\n=== Same, QLIKE after recalibration (%)")
    print(summary.pivot_table(index=["Variant", "Method"], columns="Bits",
                              values="QLIKE_cal_degr_%").reindex(SHOW, level=1).round(2).to_string())
    cols = ["Variant", "Bits", "Metric", "Comparison", "Improvement_Percent", "Wins", "Losses",
            "Folds_won", "Wilcoxon_p_Holm"]
    show = tests[tests.Bits.isin([2, 3]) & tests.Metric.isin(["QLIKE", "QLIKE_cal"])]
    print("\n=== Key comparisons, 3 and 2 bits (Improvement > 0 = first better)  ->  gptq_tests.csv")
    print(show[cols].to_string(index=False, float_format=fmt))
    print("\n(4-bit, LogMSE and stress-day comparisons are in gptq_tests.csv)")


def main() -> None:
    ref = BASE / "results_baselines" / "baseline_runs.csv"
    if not ref.exists():
        raise SystemExit(f"{ref} not found - run baselines_v2.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(ref)
    rows, checked = [], []
    for variant, out_dir in bl.VARIANTS.items():
        if variant in set(base.Variant) and (BASE / out_dir).exists():
            print(f"{variant}: GPTQ x {len(GPTQ_METHODS)} grids x {len(BIT_WIDTHS)} bit widths...", flush=True)
            rows += run_variant(variant, out_dir, checked)
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "gptq_runs.csv", index=False)
    keep = base[base.Method.isin(["FP32", *SHOW])][g.columns.intersection(base.columns)]
    analyse(pd.concat([keep, g], ignore_index=True))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
