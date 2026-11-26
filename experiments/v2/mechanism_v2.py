"""
Mechanism analysis: WHY does rotation help at 2 bits, and why does the
pooled model suffer more from direct quantization?

    python experiments/v2/mechanism_v2.py

Reads the trained models of both variants (experiments/v2/outputs and
outputs_pooled, whichever exist) and their run_metrics.csv. Writes to
experiments/v2/results_mechanism/:

  mechanism_per_model.csv  one row per trained model
  mechanism_summary.csv    averages per variant (the table for Section 5.5)
  mechanism_link.csv       does weight-level error explain forecast damage?

What is measured on the weight MATRICES (biases are never quantized):
  Kurtosis         excess kurtosis of all weights (0 = Gaussian; high = heavy
                   tails, i.e. a few very large weights)
  Crest_*          mean over 128-weight blocks of  max|v| / RMS(v), in the
                   domain that is actually quantized (raw for Direct, rotated
                   for FWHT / RFWHT). Lower = flatter block = less range wasted
  ZeroShare_*_W2   share of values rounded to 0 at 2 bits
  RelErr_*_W*      ||W - W_hat||^2 / ||W||^2 after quantize + dequantize
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

import quantizer_v2 as qz
from config_v2 import BIT_WIDTHS, BLOCK_SIZE, COINS, FOLDS, METHODS, ROOT, SEEDS

BASE = ROOT / "experiments" / "v2"
OUT = BASE / "results_mechanism"
VARIANTS = {"percoin": ("outputs", "results"), "pooled": ("outputs_pooled", "results_pooled")}


def load_state(path) -> dict[str, np.ndarray]:
    return {k: v.numpy().astype(np.float64) for k, v in torch.load(path, map_location="cpu").items()}


def block_values(flat: np.ndarray, method: str, seed: int, tensor_index: int):
    """Yield each block exactly as the quantizer sees it."""
    for bi, start in enumerate(range(0, flat.size, BLOCK_SIZE)):
        yield qz._forward(flat[start:start + BLOCK_SIZE], method, seed, tensor_index, bi)


def weight_stats(state: dict, seed: int) -> dict:
    mats = [(ti, name, w) for ti, (name, w) in enumerate(state.items()) if w.ndim >= 2]
    all_w = np.concatenate([w.reshape(-1) for _, _, w in mats])
    row = {"Kurtosis": float(stats.kurtosis(all_w)),
           "Max_abs_over_std": float(np.abs(all_w).max() / all_w.std())}

    for method in METHODS:
        crests, zero, count = [], 0, 0
        for ti, _, w in mats:
            for v in block_values(w.reshape(-1), method, seed, ti):
                rms = np.sqrt(np.mean(v ** 2))
                peak = np.abs(v).max()
                if rms > 0:
                    crests.append(peak / rms)
                # 2-bit symmetric: levels {-1, 0, +1} x scale, scale = peak
                zero += int(np.sum(np.abs(v) < 0.5 * peak)) if peak > 0 else v.size
                count += v.size
        row[f"Crest_{method}"] = float(np.mean(crests))
        row[f"ZeroShare_{method}_W2"] = zero / count

    ref = sum(float(np.sum(w ** 2)) for _, _, w in mats)
    for bits in BIT_WIDTHS:
        for method in METHODS:
            blob, _ = qz.quantize_state(state, bits, method, seed=seed)
            restored = qz.dequantize(blob)
            err = sum(float(np.sum((restored[name] - w) ** 2)) for _, name, w in mats)
            row[f"RelErr_{method}_W{bits}"] = err / ref
    return row


def damage_table(results_dir) -> pd.DataFrame | None:
    path = BASE / results_dir / "run_metrics.csv"
    if not path.exists():
        return None
    runs = pd.read_csv(path)
    wide = runs[runs.Seed >= 0].pivot_table(index=["Fold", "Coin", "Seed"],
                                            columns="Method", values="QLIKE")
    out = pd.DataFrame(index=wide.index)
    for bits in BIT_WIDTHS:
        for method in METHODS:
            out[f"Damage_{method}_W{bits}"] = 100 * (wide[f"{method}_W{bits}"] / wide["FP32"] - 1)
    return out.reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, (out_dir, _) in VARIANTS.items():
        for fold in FOLDS:
            for seed in SEEDS:
                # Pooled: one model per fold and seed (the same file sits in each coin folder).
                coins = COINS if variant == "percoin" else COINS[:1]
                for coin in coins:
                    path = BASE / out_dir / fold / coin / f"seed_{seed}" / "model.pth"
                    if not path.exists():
                        continue
                    row = {"Variant": variant, "Fold": fold, "Seed": seed,
                           "Coin": coin if variant == "percoin" else "ALL"}
                    row.update(weight_stats(load_state(path), seed))
                    rows.append(row)
        print(f"{variant}: {sum(r['Variant'] == variant for r in rows)} models analysed", flush=True)

    if not rows:
        raise SystemExit("No trained models found - run the training scripts first.")
    per_model = pd.DataFrame(rows)
    per_model.to_csv(OUT / "mechanism_per_model.csv", index=False)

    # ---- summary per variant (Section 5.5 table) ------------------------
    cols = (["Kurtosis", "Max_abs_over_std"] + [f"Crest_{m}" for m in METHODS]
            + [f"ZeroShare_{m}_W2" for m in METHODS]
            + [f"RelErr_{m}_W{b}" for b in BIT_WIDTHS for m in METHODS])
    summary = per_model.groupby("Variant")[cols].mean().T
    summary.index.name = "Statistic"
    summary = summary.reset_index()
    summary.to_csv(OUT / "mechanism_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== Weight statistics (mean over models)  ->  mechanism_summary.csv")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # Paired test: is the rotated block flatter than the raw block?
    print("\n=== Crest factor: rotated vs raw (paired over models, Wilcoxon)")
    for variant, g in per_model.groupby("Variant"):
        for m in ["FWHT", "RFWHT"]:
            p = stats.wilcoxon(g["Crest_Direct"], g[f"Crest_{m}"]).pvalue if len(g) > 1 else float("nan")
            print(f"{variant:8s} {m:5s}: raw {g['Crest_Direct'].mean():.2f} -> rotated "
                  f"{g[f'Crest_{m}'].mean():.2f}  (p = {p:.2g})")

    # ---- link weight error -> forecast damage ---------------------------
    links = []
    for variant, (_, res_dir) in VARIANTS.items():
        dmg = damage_table(res_dir)
        g = per_model[per_model.Variant == variant]
        if dmg is None or g.empty:
            continue
        if variant == "pooled":  # one model serves all coins: average its damage over coins
            dmg = dmg.groupby(["Fold", "Seed"], as_index=False).mean(numeric_only=True)
            merged = g.merge(dmg, on=["Fold", "Seed"])
        else:
            merged = g.merge(dmg, on=["Fold", "Coin", "Seed"])
        for bits in BIT_WIDTHS:
            for method in METHODS:
                rho, p = stats.spearmanr(merged[f"RelErr_{method}_W{bits}"],
                                         merged[f"Damage_{method}_W{bits}"])
                links.append({"Variant": variant, "Bits": bits, "Method": method,
                              "N_models": len(merged), "Spearman_rho": rho, "p": p,
                              "Mean_RelErr": merged[f"RelErr_{method}_W{bits}"].mean(),
                              "Mean_QLIKE_damage_%": merged[f"Damage_{method}_W{bits}"].mean()})
            # Does a bigger error reduction from rotation give a bigger forecast gain?
            for m in ["FWHT", "RFWHT"]:
                err_gain = merged[f"RelErr_Direct_W{bits}"] - merged[f"RelErr_{m}_W{bits}"]
                dmg_gain = merged[f"Damage_Direct_W{bits}"] - merged[f"Damage_{m}_W{bits}"]
                rho, p = stats.spearmanr(err_gain, dmg_gain)
                links.append({"Variant": variant, "Bits": bits, "Method": f"{m} gain vs Direct",
                              "N_models": len(merged), "Spearman_rho": rho, "p": p})
    if links:
        link = pd.DataFrame(links)
        link.to_csv(OUT / "mechanism_link.csv", index=False)
        print("\n=== Does weight error explain forecast damage? (Spearman over models)  ->  mechanism_link.csv")
        print(link.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
