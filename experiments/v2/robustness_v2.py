"""
Robustness of the rotation gain (review points M5 and M6).

    python experiments/v2/robustness_v2.py            # both parts
    python experiments/v2/robustness_v2.py --part ci  # part A only (seconds)
    python experiments/v2/robustness_v2.py --part signs --draws 10

Run baselines_v2.py first: both parts read results_baselines/baseline_runs.csv.

Part A - fold dependence (no models needed)
    Are the method differences carried by one test year?  For every key
    comparison it reports the improvement in each of the 4 folds, the
    range when one fold is left out, and two 95% confidence intervals:
      CI_boot  cluster bootstrap: resample folds, then coins inside folds
      CI_t     t interval on the 4 fold means (df = 3, conservative)

Part B - random sign draw
    RFWHT multiplies each block by random +-1 signs from the model seed.
    Is the reported gain a lucky draw?  Every model is re-quantized with
    K sign draws (draw 0 = the signs used in the paper, so it must
    reproduce baseline_runs.csv), and with plain FWHT (no signs).
    Reports the spread of degradation across draws and, per draw, the
    comparison with the matching unrotated method.

Nothing existing is changed. Results go to experiments/v2/results_robustness/.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy import stats

import baselines_v2 as bl
import quantizer_v2 as qz
from config_v2 import COINS, FOLDS, SEEDS
from data_v2 import Standardizer, make_fold_data
from stats_v2 import paired_comparison

BASE = bl.BASE
RUNS = BASE / "results_baselines" / "baseline_runs.csv"
OUT = BASE / "results_robustness"
METRICS = ["QLIKE", "QLIKE_cal", "LogMSE", "QLIKE_Stress"]
BOOT = 10_000
SIGN_BITS = [3, 2]

# Rotated method -> the unrotated method with the same grid and size
PAIRS = {"RFWHT": "Direct", "RFWHT_Clip": "Clip", "RFWHT_AsymClip": "AsymClip"}
NO_SIGN = {"FWHT": "RFWHT", "FWHT_AsymClip": "RFWHT_AsymClip"}   # rotation without signs


# ================================================================ part A
def units(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    r = runs.copy()
    r["Version"] = np.where(r.Method == "FP32", "FP32", r.Method + "_W" + r.Bits.astype(str))
    return r.groupby(["Fold", "Coin", "Version"])[metric].mean().unstack("Version")


def improvement(ref: np.ndarray, cand: np.ndarray) -> float:
    return 100 * (ref.mean() - cand.mean()) / ref.mean()


def fold_ci(ref: pd.Series, cand: pd.Series, rng) -> dict:
    folds = sorted(ref.index.get_level_values("Fold").unique())
    by_fold = {f: (ref.xs(f, level="Fold").values, cand.xs(f, level="Fold").values) for f in folds}
    per_fold = {f: improvement(*by_fold[f]) for f in folds}
    loo = [improvement(np.concatenate([by_fold[g][0] for g in folds if g != f]),
                       np.concatenate([by_fold[g][1] for g in folds if g != f])) for f in folds]
    boot = np.empty(BOOT)
    for b in range(BOOT):
        pick = rng.choice(len(folds), len(folds))
        r_parts, c_parts = [], []
        for i in pick:
            r_f, c_f = by_fold[folds[i]]
            j = rng.choice(len(r_f), len(r_f))
            r_parts.append(r_f[j]); c_parts.append(c_f[j])
        boot[b] = improvement(np.concatenate(r_parts), np.concatenate(c_parts))
    fm = np.array(list(per_fold.values()))
    half = stats.t.ppf(0.975, len(fm) - 1) * fm.std(ddof=1) / np.sqrt(len(fm))
    out = {"Improvement_Percent": improvement(ref.values, cand.values),
           **{f"{f}_%": v for f, v in per_fold.items()},
           "LOFO_min_%": min(loo), "LOFO_max_%": max(loo),
           "CI_boot_lo": np.percentile(boot, 2.5), "CI_boot_hi": np.percentile(boot, 97.5),
           "CI_t_lo": fm.mean() - half, "CI_t_hi": fm.mean() + half}
    same_sign = np.sign(out["LOFO_min_%"]) == np.sign(out["LOFO_max_%"]) != 0
    boot_clear = out["CI_boot_lo"] > 0 or out["CI_boot_hi"] < 0
    out["Verdict"] = ("robust" if boot_clear and same_sign and
                      (out["CI_t_lo"] > 0 or out["CI_t_hi"] < 0)
                      else "fold-sensitive" if boot_clear and same_sign else "not clear")
    return out


def part_ci(runs: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    rows = []
    for variant, g in runs.groupby("Variant"):
        for metric in METRICS:
            t = units(g, metric)
            for bits in [4, 3, 2]:
                for a, b in bl.COMPARISONS:
                    va, vb = t[f"{a}_W{bits}"], t[f"{b}_W{bits}"]
                    ok = va.notna() & vb.notna()
                    rows.append({"Variant": variant, "Metric": metric, "Bits": bits,
                                 "Comparison": f"{a} vs {b}", **fold_ci(vb[ok], va[ok], rng)})
    return pd.DataFrame(rows)


# ================================================================ part B
def quantize_signs(state: dict, method: str, bits: int, sign_seed: int | None):
    """Like baselines_v2.quantize_state, but with a chosen sign seed (None = no signs)."""
    base = NO_SIGN.get(method, method)
    _, asym, clip, block = bl.METHODS[base]
    out = {}
    for ti, (name, w) in enumerate(state.items()):
        w = np.asarray(w, dtype=np.float64)
        if w.ndim < 2:
            out[name] = w.astype(np.float32)
            continue
        flat = w.reshape(-1)
        L = min(block, flat.size)
        V = flat.reshape(-1, L)
        if sign_seed is None:
            D = np.ones_like(V)
        else:
            D = np.stack([qz.random_signs(sign_seed, ti, bi, L) for bi in range(V.shape[0])])
        V = bl.fwht_rows(V * D)
        R = bl.quant_asym(V, bits) if asym else bl.quant_sym(V, bits, clip)
        out[name] = (bl.fwht_rows(R) * D).reshape(w.shape).astype(np.float32)
    return out


def sign_seed(seed: int, draw: int) -> int:
    return seed if draw == 0 else seed + 100_003 * draw


def run_signs(variant: str, out_dir: str, draws: int) -> list[dict]:
    rows, done, cache_fd, cache_q = [], 0, {}, {}
    jobs = [(m, d) for m in PAIRS for d in range(draws)] + [(m, -1) for m in NO_SIGN]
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
                key = (fold, seed) if variant == "pooled" else (fold, coin, seed)
                for bits in SIGN_BITS:
                    for method, draw in jobs:
                        ck = key + (method, bits, draw)
                        if ck not in cache_q:
                            ss = None if draw < 0 else sign_seed(seed, draw)
                            cache_q[ck] = quantize_signs(state, method, bits, ss)
                        lv, lt = bl.forecasts(cache_q[ck], fd, y_s)
                        sc = bl.score(fd, y_s, meta["smear"], lv, lt)
                        rows.append({"Variant": variant, "Fold": fold, "Coin": coin, "Seed": seed,
                                     "Bits": bits, "Method": method, "Draw": draw,
                                     **{m: sc[m] for m in METRICS}})
                if variant == "pooled" and len(cache_q) > 3000:
                    cache_q.clear()
                elif variant == "percoin":
                    cache_q.clear()
                done += 1
                if done % 20 == 0:
                    print(f"  {variant}: {done} models done", flush=True)
    print(f"{variant}: {done} models re-quantized", flush=True)
    return rows


def part_signs(runs: pd.DataFrame, draws: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for variant, out_dir in bl.VARIANTS.items():
        if variant in set(runs.Variant) and (BASE / out_dir).exists():
            print(f"{variant}: {len(PAIRS)} rotated methods x {draws} sign draws "
                  f"+ {len(NO_SIGN)} no-sign versions, bits {SIGN_BITS}...", flush=True)
            rows += run_signs(variant, out_dir, draws)
    sr = pd.DataFrame(rows)

    # check: draw 0 must reproduce baselines_v2.py
    ref = runs[runs.Method.isin(PAIRS)][["Variant", "Fold", "Coin", "Seed", "Bits", "Method", "QLIKE"]]
    m = sr[sr.Draw == 0].merge(ref, on=["Variant", "Fold", "Coin", "Seed", "Bits", "Method"],
                               suffixes=("", "_ref"))
    gap = float(np.max(np.abs(m.QLIKE - m.QLIKE_ref) / m.QLIKE_ref)) if len(m) else np.nan
    print(f"check: draw 0 vs baselines_v2.py, {len(m)} versions, max relative QLIKE difference {gap:.1e}")
    if len(m) == 0 or gap > 1e-4:
        raise SystemExit("Draw 0 does not match baselines_v2.py - stopping.")

    keys = ["Variant", "Fold", "Coin"]
    base = runs.groupby(keys + ["Method", "Bits"])[METRICS].mean().reset_index()
    fp = base[base.Method == "FP32"].drop(columns=["Method", "Bits"])
    unit = sr.groupby(keys + ["Bits", "Method", "Draw"])[METRICS].mean().reset_index()

    spread, tests = [], []
    for (variant, bits, method), g in unit.groupby(["Variant", "Bits", "Method"]):
        g = g.merge(fp, on=keys, suffixes=("", "_fp"))
        partner = PAIRS.get(method)
        ref_u = (base[(base.Variant == variant) & (base.Bits == bits) & (base.Method == partner)]
                 if partner else None)
        for metric in METRICS:
            deg = g.groupby("Draw").apply(
                lambda d: 100 * (d[metric] / d[f"{metric}_fp"] - 1).mean(), include_groups=False)
            row = {"Variant": variant, "Bits": bits, "Method": method, "Metric": metric,
                   "Draws": int((deg.index >= 0).sum())}
            if method in PAIRS:
                d = deg[deg.index >= 0]
                row.update({"Degr_%": d.loc[0], "Draws_mean_%": d.mean(), "Draws_sd_%": d.std(ddof=1),
                            "Draws_min_%": d.min(), "Draws_max_%": d.max(),
                            "Rank_among_draws": f"{int((d < d.loc[0]).sum()) + 1}/{len(d)} (paper signs)"})
                # each draw against the unrotated partner, same units
                r = ref_u.set_index(keys)[metric]
                for draw, dg in g.groupby("Draw"):
                    c = dg.set_index(keys)[metric]
                    res = paired_comparison(r.loc[c.index].values, c.values)
                    tests.append({"Variant": variant, "Bits": bits, "Metric": metric,
                                  "Comparison": f"{method} vs {partner}", "Draw": draw, **res})
            else:
                rot = unit[(unit.Variant == variant) & (unit.Bits == bits) & (unit.Method == NO_SIGN[method])]
                rot = rot.merge(fp, on=keys, suffixes=("", "_fp"))
                rd = rot.groupby("Draw").apply(
                    lambda d: 100 * (d[metric] / d[f"{metric}_fp"] - 1).mean(), include_groups=False)
                row.update({"Draws": len(rd), "Degr_%": deg.iloc[0], "Draws_mean_%": rd.mean(),
                            "Draws_sd_%": rd.std(ddof=1), "Draws_min_%": rd.min(), "Draws_max_%": rd.max(),
                            "Rank_among_draws": f"{int((rd < deg.iloc[0]).sum()) + 1}/{len(rd) + 1} "
                                                f"(no signs, vs {NO_SIGN[method]} draws)"})
            spread.append(row)
    spread = pd.DataFrame(spread)
    tests = pd.DataFrame(tests)

    summ = []
    for (variant, bits, metric, comp), g in tests.groupby(["Variant", "Bits", "Metric", "Comparison"]):
        summ.append({"Variant": variant, "Bits": bits, "Metric": metric, "Comparison": comp,
                     "Draws": len(g), "Impr_draw0_%": g.loc[g.Draw == 0, "Improvement_Percent"].iloc[0],
                     "Impr_mean_%": g.Improvement_Percent.mean(), "Impr_min_%": g.Improvement_Percent.min(),
                     "Impr_max_%": g.Improvement_Percent.max(),
                     "Draws_better": f"{int((g.Improvement_Percent > 0).sum())}/{len(g)}",
                     "Draws_p<0.05": f"{int((g.Wilcoxon_p < 0.05).sum())}/{len(g)}",
                     "Median_Wins": float(g.Wins.median())})
    sr.to_csv(OUT / "sign_runs.csv", index=False)
    tests.to_csv(OUT / "sign_tests_by_draw.csv", index=False)
    return spread, pd.DataFrame(summ)


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["ci", "signs", "both"], default="both")
    ap.add_argument("--draws", type=int, default=10, help="sign draws per model (draw 0 = paper)")
    args = ap.parse_args()
    if not RUNS.exists():
        raise SystemExit(f"{RUNS} not found - run baselines_v2.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RUNS)
    pd.set_option("display.width", 250)
    fmt = lambda v: f"{v:.3g}"

    if args.part in ("ci", "both"):
        ci = part_ci(runs)
        ci.to_csv(OUT / "fold_ci.csv", index=False)
        cols = ["Variant", "Bits", "Comparison", "Improvement_Percent",
                *[f"{f}_%" for f in FOLDS], "LOFO_min_%", "LOFO_max_%",
                "CI_boot_lo", "CI_boot_hi", "CI_t_lo", "CI_t_hi", "Verdict"]
        for metric in ["QLIKE", "QLIKE_cal"]:
            show = ci[(ci.Metric == metric) & ci.Bits.isin([2, 3])]
            print(f"\n=== Part A: fold dependence, {metric} (improvement % > 0 = first method better)"
                  "  ->  fold_ci.csv")
            print(show[cols].to_string(index=False, float_format=fmt))

    if args.part in ("signs", "both"):
        spread, summ = part_signs(runs, args.draws)
        spread.to_csv(OUT / "sign_spread.csv", index=False)
        summ.to_csv(OUT / "sign_summary.csv", index=False)
        print("\n=== Part B1: QLIKE degradation vs FP32. Degr_% = paper signs (or no signs for FWHT rows);"
              "\n    Draws_* = spread over the random sign draws. Rank 1 = lowest degradation  ->  sign_spread.csv")
        print(spread[spread.Metric == "QLIKE"].drop(columns="Metric").to_string(index=False, float_format=fmt))
        print("\n=== Part B2: rotated vs unrotated method, per sign draw  ->  sign_summary.csv")
        show = summ[summ.Metric.isin(["QLIKE", "QLIKE_cal"])]
        print(show.to_string(index=False, float_format=fmt))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
