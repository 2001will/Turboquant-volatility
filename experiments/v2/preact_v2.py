"""
Direct test of the error-structure explanation (Section 5.5).

    python experiments/v2/preact_v2.py

Claim to test: rotated quantization has LARGER weight error but SMALLER
damage, because its error is dense, zero-mean noise that partly cancels in
the LSTM's matrix-vector products, while direct 2-bit error is structured
(pruning-like) and systematically shrinks the signal.

For every trained model and every quantized version we feed the REAL test
windows and measure, at every time step and gate unit:

    z = W_ih x_t + W_hh h_{t-1} + b      (gate pre-activations)

using the FP32 model's own inputs x_t and hidden states h_{t-1}, so only
the weight error differs. Reported per version:

  PreErr       ||z_q - z||^2 / ||z||^2         size of the error where it acts
  Shrink       <z_q, z> / <z, z>               1 = unbiased; < 1 = signal shrunk
  ErrSignalCorr corr(z_q - z, z)               ~0 = noise-like; < 0 = shrinkage
  HiddenErr    ||h_T^q - h_T||^2 / ||h_T||^2   end-to-end, full quantized run
  Amplification PreErr / weight RelErr         how much weight error reaches z
  ShrinkLoss   1 - Shrink (used as a damage predictor in preact_link.csv)

Then: which of these explains forecast (QLIKE) damage across models?

Outputs in experiments/v2/results_mechanism/:
    preact_per_model.csv, preact_summary.csv, preact_tests.csv, preact_link.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

import quantizer_v2 as qz
from config_v2 import BIT_WIDTHS, COINS, FOLDS, METHODS, ROOT, SEEDS
from data_v2 import make_fold_data

BASE = ROOT / "experiments" / "v2"
OUT = BASE / "results_mechanism"
VARIANTS = {"percoin": ("outputs", "results"), "pooled": ("outputs_pooled", "results_pooled")}
VERSIONS = [(m, b) for b in BIT_WIDTHS for m in METHODS]


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def lstm_forward(state: dict, X: np.ndarray, teacher_h=None):
    """
    NumPy copy of torch.nn.LSTM (gate order i, f, g, o) + linear head.
    X: (batch, time, features). If teacher_h is given (list of h_{t-1} per
    step), pre-activations use those hidden states instead of the model's own.
    Returns prediction, list of pre-activations z_t, list of h_{t-1} used.
    """
    W_ih, W_hh = state["lstm.weight_ih_l0"], state["lstm.weight_hh_l0"]
    b = state["lstm.bias_ih_l0"] + state["lstm.bias_hh_l0"]
    H = W_hh.shape[1]
    n, T, _ = X.shape
    h = np.zeros((n, H))
    c = np.zeros((n, H))
    zs, hs = [], []
    for t in range(T):
        h_prev = teacher_h[t] if teacher_h is not None else h
        hs.append(h_prev)
        z = X[:, t, :] @ W_ih.T + h_prev @ W_hh.T + b
        zs.append(z)
        if teacher_h is None:
            i, f, g, o = np.split(z, 4, axis=1)
            c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
            h = sigmoid(o) * np.tanh(c)
    pred = h @ state["output_layer.weight"].T + state["output_layer.bias"]
    return pred.reshape(-1), zs, hs, h


def check_against_torch(state: dict, X: np.ndarray) -> None:
    """Make sure the NumPy LSTM is exactly the trained PyTorch model."""
    import torch
    from train_v2 import VolatilityLSTM
    model = VolatilityLSTM()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in state.items()})
    model.eval()
    with torch.no_grad():
        ref = model(torch.tensor(X, dtype=torch.float32)).numpy().reshape(-1)
    ours = lstm_forward(state, X)[0]
    gap = np.max(np.abs(ref - ours))
    if gap > 1e-4:
        raise SystemExit(f"NumPy LSTM differs from PyTorch by {gap:.2e} - stopping.")
    print(f"Check passed: NumPy LSTM matches PyTorch (max difference {gap:.1e})")


def load_state(path) -> dict:
    import torch
    return {k: v.numpy().astype(np.float64) for k, v in torch.load(path, map_location="cpu").items()}


def measure(state: dict, X: np.ndarray, seed: int) -> list[dict]:
    _, z_fp, h_fp, hT_fp = lstm_forward(state, X)
    z_ref = np.concatenate(z_fp).reshape(-1)
    zz = float(z_ref @ z_ref)
    mats = [k for k, v in state.items() if v.ndim >= 2]
    w_ref = sum(float(np.sum(state[k] ** 2)) for k in mats)

    rows = []
    for method, bits in VERSIONS:
        blob, _ = qz.quantize_state(state, bits, method, seed=seed)
        q = {k: v.astype(np.float64) for k, v in qz.dequantize(blob).items()}
        w_err = sum(float(np.sum((q[k] - state[k]) ** 2)) for k in mats) / w_ref

        # Same inputs and FP32 hidden states -> only the weights differ.
        _, z_q, _, _ = lstm_forward(q, X, teacher_h=h_fp)
        zq = np.concatenate(z_q).reshape(-1)
        dz = zq - z_ref
        pre_err = float(dz @ dz) / zz

        # Full quantized run -> how much the error grows through the recurrence.
        _, _, _, hT_q = lstm_forward(q, X)
        hidden_err = float(np.sum((hT_q - hT_fp) ** 2) / np.sum(hT_fp ** 2))

        rows.append({"Method": method, "Bits": bits, "WeightErr": w_err, "PreErr": pre_err,
                     "Shrink": float(zq @ z_ref) / zz,
                     "ErrSignalCorr": float(np.corrcoef(dz, z_ref)[0, 1]),
                     "HiddenErr": hidden_err,
                     "Amplification": pre_err / w_err if w_err > 0 else np.nan})
    return rows


def damage_table(results_dir) -> pd.DataFrame | None:
    path = BASE / results_dir / "run_metrics.csv"
    if not path.exists():
        return None
    runs = pd.read_csv(path)
    wide = runs[runs.Seed >= 0].pivot_table(index=["Fold", "Coin", "Seed"], columns="Method", values="QLIKE")
    long = []
    for method, bits in VERSIONS:
        d = (100 * (wide[f"{method}_W{bits}"] / wide["FP32"] - 1)).rename("Damage").reset_index()
        d["Method"], d["Bits"] = method, bits
        long.append(d)
    return pd.concat(long)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--skip-check", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cache = {}

    def inputs(coin, fold):
        if (coin, fold) not in cache:
            cache[(coin, fold)] = make_fold_data(coin, fold)["X_test"].astype(np.float64)
        return cache[(coin, fold)]

    print("Working... progress is printed every 10 models (about 5-10 minutes in total).", flush=True)
    rows, checked = [], a.skip_check
    for variant in a.variants:
        out_dir = VARIANTS[variant][0]
        count = 0
        for fold in FOLDS:
            for seed in SEEDS:
                groups = ([(c, [c]) for c in COINS] if variant == "percoin"
                          else [("ALL", COINS)])
                for label, coins in groups:
                    path = BASE / out_dir / fold / coins[0] / f"seed_{seed}" / "model.pth"
                    if not path.exists():
                        continue
                    state = load_state(path)
                    X = np.concatenate([inputs(c, fold) for c in coins])
                    if not checked:
                        check_against_torch(state, X[:64])
                        checked = True
                    for r in measure(state, X, seed):
                        rows.append({"Variant": variant, "Fold": fold, "Coin": label, "Seed": seed, **r})
                    count += 1
                    if count % 10 == 0:
                        print(f"  {variant}: {count} models done ({fold})", flush=True)
        print(f"{variant}: {count} models analysed", flush=True)
    if not rows:
        raise SystemExit("No trained models found.")

    per = pd.DataFrame(rows)
    per.to_csv(OUT / "preact_per_model.csv", index=False)
    pd.set_option("display.width", 220)
    fmt = lambda v: f"{v:.4g}"

    # ---- summary -------------------------------------------------------
    cols = ["WeightErr", "PreErr", "Amplification", "Shrink", "ErrSignalCorr", "HiddenErr"]
    summary = per.groupby(["Variant", "Bits", "Method"], sort=False)[cols].mean().reset_index()
    summary = summary.sort_values(["Variant", "Bits", "Method"], ascending=[True, False, True])
    summary.to_csv(OUT / "preact_summary.csv", index=False)
    print("\n=== Error where it acts (mean over models)  ->  preact_summary.csv")
    print(summary.to_string(index=False, float_format=fmt))

    # ---- paired tests: rotated vs direct, per model --------------------
    tests = []
    for (variant, bits), g in per.groupby(["Variant", "Bits"]):
        w = g.pivot_table(index=["Fold", "Coin", "Seed"], columns="Method", values=cols)
        for m in ["FWHT", "RFWHT"]:
            for col in ["WeightErr", "PreErr", "HiddenErr", "Shrink"]:
                d, r = w[(col, "Direct")], w[(col, m)]
                tests.append({"Variant": variant, "Bits": bits, "Comparison": f"{m} vs Direct",
                              "Statistic": col, "Direct": d.mean(), "Rotated": r.mean(),
                              "Rotated_lower_%": 100 * float((r < d).mean()),
                              "Wilcoxon_p": stats.wilcoxon(d, r).pvalue})
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "preact_tests.csv", index=False)
    print("\n=== Rotated vs direct, paired over models  ->  preact_tests.csv")
    print(tests[tests.Bits == 2].to_string(index=False, float_format=fmt))
    print("(all bit widths are in the CSV)")

    # ---- which error explains forecast damage? -------------------------
    links = []
    for variant in a.variants:
        dmg = damage_table(VARIANTS[variant][1])
        if dmg is None:
            continue
        if variant == "pooled":
            dmg = dmg.groupby(["Fold", "Seed", "Method", "Bits"], as_index=False)["Damage"].mean()
            m = per[per.Variant == variant].merge(dmg, on=["Fold", "Seed", "Method", "Bits"])
        else:
            m = per[per.Variant == variant].merge(dmg, on=["Fold", "Coin", "Seed", "Method", "Bits"])
        for bits in BIT_WIDTHS:
            g = m[m.Bits == bits]
            g = g.assign(ShrinkLoss=1 - g["Shrink"])
            for col in ["WeightErr", "PreErr", "HiddenErr", "ShrinkLoss"]:
                rho_all, p_all = stats.spearmanr(g[col], g["Damage"])
                links.append({"Variant": variant, "Bits": bits, "Predictor": col,
                              "Scope": "all 3 methods pooled", "N": len(g),
                              "Spearman_rho": rho_all, "p": p_all})
    if links:
        link = pd.DataFrame(links)
        link.to_csv(OUT / "preact_link.csv", index=False)
        print("\n=== Which error predicts QLIKE damage? (all methods together)  ->  preact_link.csv")
        print(link.to_string(index=False, float_format=fmt))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
