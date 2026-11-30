"""
Model-size scaling study: does "clipping first, rotation second" hold for
larger forecasters, where low-bit storage actually matters?

    python experiments/v2/scaling_v2.py --workers 6            # train + evaluate
    python experiments/v2/scaling_v2.py --hidden 64 --workers 6  # one size only
    python experiments/v2/scaling_v2.py --eval-only            # re-analyse

Pooled LSTM (same data, splits, inputs and training settings as
train_pooled_v2.py) with hidden sizes 32, 64 and 128, 5 seeds x 4 folds.
Hidden size 32 reuses the existing pooled models (first 5 seeds), so only
64 and 128 are trained. Training is resumable: finished runs are skipped,
so you can stop with Ctrl+C and start again later.

Every model is quantized with the 8 quantizers of baselines_v2.py at
4, 3 and 2 bits. Nothing existing is changed. New models go to
experiments/v2/outputs_scaling/, results to experiments/v2/results_scaling/.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import baselines_v2 as bl
from config_v2 import (BATCH_SIZE, BIT_WIDTHS, COINS, FEATURES, FOLDS,
                       LEARNING_RATE, MAX_EPOCHS, PATIENCE, SEEDS)
from data_v2 import Standardizer, har_forecast, make_fold_data
from stats_v2 import holm, paired_comparison, qlike_series
from train_v2 import VolatilityLSTM, set_seed

BASE = bl.BASE
MODELS = BASE / "outputs_scaling"
OUT = BASE / "results_scaling"
SIZES = [32, 64, 128]
N_SEEDS = 5
HEADER_BYTES = 635          # JSON header of the .tqv2 file (measured, Table 12)
COMPARE = [("Clip", "Direct"), ("RFWHT", "Direct"), ("RFWHT", "Clip"),
           ("RFWHT_Clip", "Clip"), ("RFWHT_AsymClip", "AsymClip")]


def model_dir(hidden: int, fold: str, seed: int):
    if hidden == 32:   # existing pooled models (identical in every coin folder)
        return BASE / "outputs_pooled" / fold / COINS[0] / f"seed_{seed}"
    return MODELS / f"H{hidden}" / fold / f"seed_{seed}"


def done(hidden, fold, seed) -> bool:
    d = model_dir(hidden, fold, seed)
    return (d / "model.pth").exists() and (d / "meta.json").exists()


# ------------------------------------------------------------- training
def train(hidden: int, fold: str, seed: int) -> str:
    torch.set_num_threads(1)
    set_seed(seed)
    fds = {coin: make_fold_data(coin, fold) for coin in COINS}
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xtr = to_t(np.concatenate([fds[c]["X_train"] for c in COINS]))
    ytr = to_t(np.concatenate([fds[c]["y_train"] for c in COINS]))
    Xva = to_t(np.concatenate([fds[c]["X_val"] for c in COINS]))
    yva = to_t(np.concatenate([fds[c]["y_val"] for c in COINS]))

    model = VolatilityLSTM(len(FEATURES), hidden)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, epochs = float("inf"), None, 0, 0
    start = time.perf_counter()
    for epochs in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xva), yva).item()
        if v < best:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    smear = {}
    for coin in COINS:
        fd = fds[coin]
        with torch.no_grad():
            pred = model(to_t(fd["X_val"])).numpy()
        y_s = fd["y_scaler"]
        smear[coin] = float(np.mean(np.exp(y_s.inverse(fd["y_val"]) - y_s.inverse(pred))))
    out = model_dir(hidden, fold, seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pth")
    (out / "meta.json").write_text(json.dumps({
        "hidden": hidden, "fold": fold, "seed": seed, "smear": smear,
        "y_scaler": {c: fds[c]["y_scaler"].to_dict() for c in COINS},
        "best_val_mse_pooled": best, "epochs": epochs, "train_seconds": seconds,
        "parameters": sum(p.numel() for p in model.parameters())}, indent=2))
    return f"H{hidden} {fold} seed {seed}: {epochs} epochs, val MSE {best:.4f}, {seconds:.0f}s"


def load(hidden, fold, seed, coin):
    """Weights, y-scaler and smearing factor for one coin."""
    d = model_dir(hidden, fold, seed)
    state = {k: v.numpy().astype(np.float64)
             for k, v in torch.load(d / "model.pth", map_location="cpu").items()}
    if hidden == 32:
        cdir = BASE / "outputs_pooled" / fold / coin / f"seed_{seed}"
        meta = json.loads((cdir / "meta.json").read_text())
        return state, Standardizer.from_dict(meta["y_scaler"]), meta["smear"]
    meta = json.loads((d / "meta.json").read_text())
    return state, Standardizer.from_dict(meta["y_scaler"][coin]), meta["smear"][coin]


# ------------------------------------------------------------- evaluation
def evaluate(sizes) -> pd.DataFrame:
    rows, fd_cache = [], {}
    for hidden in sizes:
        n = 0
        for fold in FOLDS:
            for seed in SEEDS[:N_SEEDS]:
                if not done(hidden, fold, seed):
                    print(f"  H{hidden} {fold} seed {seed}: model missing, skipped")
                    continue
                qcache = {}
                for coin in COINS:
                    if (coin, fold) not in fd_cache:
                        fd_cache[(coin, fold)] = make_fold_data(coin, fold)
                    fd = fd_cache[(coin, fold)]
                    state, y_s, smear = load(hidden, fold, seed, coin)
                    fp_bytes = sum(v.size * 4 for v in state.values())
                    base = {"Hidden": hidden, "Params": fp_bytes // 4, "Fold": fold,
                            "Coin": coin, "Seed": seed}
                    lv, lt = bl.forecasts(state, fd, y_s)
                    rows.append({**base, "Method": "FP32", "Bits": 32, "Payload_Bytes": fp_bytes,
                                 **bl.score(fd, y_s, smear, lv, lt)})
                    for bits in BIT_WIDTHS:
                        for method in bl.METHODS:
                            if (method, bits) not in qcache:
                                qcache[(method, bits)] = bl.quantize_state(state, method, bits, seed)
                            qs, payload = qcache[(method, bits)]
                            lv, lt = bl.forecasts(qs, fd, y_s)
                            rows.append({**base, "Method": method, "Bits": bits, "Payload_Bytes": payload,
                                         **bl.score(fd, y_s, smear, lv, lt)})
                n += 1
                print(f"  H{hidden}: {n} models evaluated", flush=True)
    return pd.DataFrame(rows)


def har_table() -> pd.Series:
    out = {}
    for fold in FOLDS:
        for coin in COINS:
            fd = make_fold_data(coin, fold)
            out[(fold, coin)] = qlike_series(fd["test_actual_rv"], har_forecast(fd)).mean()
    return pd.Series(out, name="HAR")


def analyse(runs: pd.DataFrame) -> None:
    har = har_table()
    summary, tests, acc = [], [], []
    for hidden, g in runs.groupby("Hidden"):
        g = g.copy()
        g["Version"] = np.where(g.Method == "FP32", "FP32", g.Method + "_W" + g.Bits.astype(str))
        tabs = {m: g.groupby(["Fold", "Coin", "Version"])[m].mean().unstack("Version")
                for m in ["QLIKE", "QLIKE_cal", "LogMSE"]}
        fp = g[g.Method == "FP32"]
        fp_bytes = int(fp.Payload_Bytes.iloc[0])
        q_fp = tabs["QLIKE"]["FP32"]
        h = har.reindex(q_fp.index)
        acc.append({"Hidden": hidden, "Params": int(fp.Params.iloc[0]), "FP32_Bytes": fp_bytes,
                    "Models": int(fp.groupby(["Fold", "Seed"]).ngroups),
                    "FP32_QLIKE": q_fp.mean(), "HAR_QLIKE": h.mean(),
                    "FP32_vs_HAR_%": 100 * (h.mean() - q_fp.mean()) / h.mean(),
                    "Units_beating_HAR": f"{int((q_fp < h).sum())}/{len(q_fp)}"})
        for bits in BIT_WIDTHS:
            for method in bl.METHODS:
                v = f"{method}_W{bits}"
                pay = int(g.loc[(g.Method == method) & (g.Bits == bits), "Payload_Bytes"].iloc[0])
                row = {"Hidden": hidden, "Bits": bits, "Method": method, "Payload_Bytes": pay,
                       "File_Bytes": pay + HEADER_BYTES, "Compression_x": fp_bytes / (pay + HEADER_BYTES)}
                for m, t in tabs.items():
                    row[f"{m}_degr_%"] = 100 * (t[v] / t["FP32"] - 1).mean()
                summary.append(row)
            for metric in ["QLIKE", "QLIKE_cal", "LogMSE"]:
                t, block = tabs[metric], []
                for a, b in COMPARE:
                    res = paired_comparison(t[f"{b}_W{bits}"], t[f"{a}_W{bits}"])
                    fa = t[f"{a}_W{bits}"].groupby(level="Fold").mean()
                    fb = t[f"{b}_W{bits}"].groupby(level="Fold").mean()
                    block.append({"Hidden": hidden, "Bits": bits, "Metric": metric,
                                  "Comparison": f"{a} vs {b}", **res,
                                  "Folds_won": f"{int((fa < fb).sum())}/{len(fa)}"})
                for item, p in zip(block, holm([x["Wilcoxon_p"] for x in block])):
                    item["Wilcoxon_p_Holm"] = p
                tests += block
    acc, summary, tests = pd.DataFrame(acc), pd.DataFrame(summary), pd.DataFrame(tests)
    acc.to_csv(OUT / "scaling_accuracy.csv", index=False)
    summary.to_csv(OUT / "scaling_summary.csv", index=False)
    tests.to_csv(OUT / "scaling_tests.csv", index=False)

    pd.set_option("display.width", 230)
    fmt = lambda v: f"{v:.4g}"
    print("\n=== FP32 accuracy by model size (QLIKE, lower = better; vs HAR > 0 = LSTM better)"
          "  ->  scaling_accuracy.csv")
    print(acc.to_string(index=False, float_format=fmt))
    print("\n=== Size and QLIKE degradation vs FP32 (%)  ->  scaling_summary.csv")
    piv = summary.pivot_table(index=["Bits", "Method"], columns="Hidden",
                              values=["File_Bytes", "QLIKE_degr_%"]).round(2)
    print(piv.to_string())
    cols = ["Hidden", "Bits", "Metric", "Comparison", "Improvement_Percent", "Wins", "Losses",
            "Folds_won", "Wilcoxon_p_Holm"]
    print("\n=== Key comparisons, 3 and 2 bits (Improvement > 0 = first better)  ->  scaling_tests.csv")
    show = tests[tests.Bits.isin([2, 3]) & tests.Metric.isin(["QLIKE", "QLIKE_cal"])]
    print(show[cols].to_string(index=False, float_format=fmt))
    print(f"\nSaved to {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=SIZES)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not a.eval_only:
        jobs = [(h, f, s) for h in a.hidden if h != 32 for f in FOLDS
                for s in SEEDS[:N_SEEDS] if not done(h, f, s)]
        print(f"Training {len(jobs)} pooled models (finished runs are skipped)...", flush=True)
        t0 = time.perf_counter()
        if a.workers == 1:
            for i, j in enumerate(jobs, 1):
                print(f"[{i}/{len(jobs)}] {train(*j)}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                futs = [pool.submit(train, *j) for j in jobs]
                for i, fut in enumerate(as_completed(futs), 1):
                    print(f"[{i}/{len(jobs)}] {fut.result()}  "
                          f"({(time.perf_counter() - t0) / 60:.0f} min so far)", flush=True)

    print("Evaluating 8 quantizers x 3 bit widths...", flush=True)
    runs = evaluate(sorted(set(a.hidden) | {32}))
    runs.to_csv(OUT / "scaling_runs.csv", index=False)

    # check: H=32 must reproduce baselines_v2.py for the same models
    ref = BASE / "results_baselines" / "baseline_runs.csv"
    if ref.exists():
        old = pd.read_csv(ref)
        old = old[old.Variant == "pooled"][["Fold", "Coin", "Seed", "Method", "Bits", "QLIKE"]]
        m = runs[runs.Hidden == 32].merge(old, on=["Fold", "Coin", "Seed", "Method", "Bits"],
                                          suffixes=("", "_old"))
        gap = float(np.max(np.abs(m.QLIKE - m.QLIKE_old) / m.QLIKE_old)) if len(m) else np.nan
        print(f"check: hidden 32 vs baselines_v2.py, {len(m)} versions, max relative QLIKE difference {gap:.1e}")
        if len(m) and gap > 1e-4:
            raise SystemExit("Hidden-32 results do not match baselines_v2.py - stopping.")
    analyse(runs)


if __name__ == "__main__":
    main()
