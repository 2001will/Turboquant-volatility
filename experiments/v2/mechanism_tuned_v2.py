"""
Forecast-direction mechanism for the TUNED quantizers (reviewer point:
"Section 5.7 explains rotation vs absmax quantization, but the headline is
rotation on top of clipping - does the same mechanism hold there?").

    python experiments/v2/mechanism_tuned_v2.py

Run baselines_v2.py first (for its checks). Same definitions as bias_v2.py:
for every test day, d_t = ln F_quantized - ln F_FP32 (same model, same day).
Per run (fold, coin, seed, version):
    Shift_Normal / Shift_Stress   mean of d_t on normal / stress days
                                  (< 0: quantization pushes forecasts DOWN)
    Scatter                       std of d_t over all test days
    UnderShare                    share of days with forecast < actual
    Damage                        QLIKE change vs FP32 (%)
    Damage_from_down              share of the extra QLIKE that falls on
                                  days where quantization lowered the forecast
Stress day = origin-day RV above the 90th percentile of training RV (as in
the paper). Versions: Direct, RFWHT (to reproduce the original Table 10),
Clip, RFWHT_Clip, AsymClip, RFWHT_AsymClip and GPTQ_AsymClip, at 3 and 2 bits.

Nothing existing is changed. Results go to experiments/v2/results_mechanism_tuned/.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from scipy import stats

import baselines_v2 as bl
import gptq_v2 as gq
from config_v2 import COINS, FOLDS, SEEDS
from data_v2 import Standardizer, make_fold_data
from stats_v2 import holm, qlike_series

BASE = bl.BASE
OUT = BASE / "results_mechanism_tuned"
BITS = [3, 2]
VERSIONS = ["Direct", "RFWHT", "Clip", "RFWHT_Clip", "AsymClip", "RFWHT_AsymClip", "GPTQ_AsymClip"]
PAIRS = [("RFWHT", "Direct"), ("RFWHT_Clip", "Clip"), ("RFWHT_AsymClip", "AsymClip"),
         ("GPTQ_AsymClip", "AsymClip"), ("RFWHT_AsymClip", "GPTQ_AsymClip")]
STATS = ["Shift_Normal", "Shift_Stress", "Scatter", "UnderShare"]


def run_stats(log_q, log_fp, fd, smear) -> dict:
    actual = fd["test_actual_rv"]
    stress = fd["test_today_rv"] > fd["stress_threshold"]
    d = log_q - log_fp
    F, Ffp = np.exp(log_q) * smear, np.exp(log_fp) * smear
    q, qfp = qlike_series(actual, F), qlike_series(actual, Ffp)
    extra = q - qfp
    tot = extra.sum()
    return {"Shift_Normal": d[~stress].mean(), "Shift_Stress": d[stress].mean() if stress.any() else np.nan,
            "Scatter": d.std(ddof=1), "UnderShare": float((F < actual).mean()),
            "Damage": 100 * (q.mean() / qfp.mean() - 1),
            "Damage_from_down": float(extra[d < 0].sum() / tot) if tot > 0 else np.nan}


def run_variant(variant: str, out_dir: str) -> list[dict]:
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
                    if variant == "percoin":
                        cache_q.clear()
                    calib = [cache_fd[(c, fold)] for c in (COINS if variant == "pooled" else [coin])]
                    Hs = gq.hessians(state, gq.calib_windows(calib, seed))
                    qs = {}
                    for bits in BITS:
                        for v in VERSIONS:
                            qs[(v, bits)] = (gq.quantize_gptq(state, v, bits, Hs) if v.startswith("GPTQ")
                                             else bl.quantize_state(state, v, bits, seed)[0])
                    cache_q[key] = qs
                _, log_fp = bl.forecasts(state, fd, y_s)
                for (v, bits), qstate in cache_q[key].items():
                    _, log_q = bl.forecasts(qstate, fd, y_s)
                    rows.append({"Variant": variant, "Fold": fold, "Coin": coin, "Seed": seed,
                                 "Method": v, "Bits": bits, **run_stats(log_q, log_fp, fd, meta["smear"])})
                if variant == "pooled" and len(cache_q) > 200:
                    cache_q.clear()
                done += 1
                if done % 20 == 0:
                    print(f"  {variant}: {done} models done", flush=True)
    print(f"{variant}: {done} models analysed", flush=True)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, out_dir in bl.VARIANTS.items():
        if (BASE / out_dir).exists():
            print(f"{variant}: {len(VERSIONS)} versions x {len(BITS)} bit widths...", flush=True)
            rows += run_variant(variant, out_dir)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "mechanism_runs.csv", index=False)

    summ = runs.groupby(["Variant", "Bits", "Method"], sort=False)[
        STATS + ["Damage", "Damage_from_down"]].mean().reset_index()
    summ.to_csv(OUT / "mechanism_summary.csv", index=False)

    tests = []
    unit = runs.groupby(["Variant", "Bits", "Method", "Fold", "Coin"])[STATS].mean()
    for (variant, bits), _ in runs.groupby(["Variant", "Bits"]):
        block = []
        for a, b in PAIRS:
            for col in STATS:
                ua = unit.loc[(variant, bits, a)][col]
                ub = unit.loc[(variant, bits, b)][col].loc[ua.index]
                ok = ua.notna() & ub.notna()
                p = stats.wilcoxon(ua[ok], ub[ok]).pvalue if ok.sum() > 5 else np.nan
                block.append({"Variant": variant, "Bits": bits, "Comparison": f"{a} vs {b}",
                              "Statistic": col, "First": ua[ok].mean(), "Second": ub[ok].mean(),
                              "Wins_first_higher": int((ua[ok] > ub[ok]).sum()), "Units": int(ok.sum()),
                              "Wilcoxon_p": p})
        for item, p in zip(block, holm([x["Wilcoxon_p"] for x in block])):
            item["Wilcoxon_p_Holm"] = p
        tests += block
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "mechanism_tests.csv", index=False)

    pd.set_option("display.width", 230)
    fmt = lambda v: f"{v:.4g}"
    print("\n=== Forecast shift (ln units), scatter and damage, mean over runs  ->  mechanism_summary.csv")
    print(summ.to_string(index=False, float_format=fmt))
    print("\n=== Paired tests on coin-fold units (Holm within variant and bit width)  ->  mechanism_tests.csv")
    print("    First/Second = mean of the statistic for each version; Shift > 0 = forecasts pushed up")
    print(tests.to_string(index=False, float_format=fmt))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
