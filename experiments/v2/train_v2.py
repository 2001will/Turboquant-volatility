"""
Step 3 - Train the FP32 LSTMs (walk-forward, many seeds).

Train everything (resumable - finished runs are skipped):
    python experiments/v2/train_v2.py --workers 6

Quick test first (1 coin, 1 fold, 2 seeds, ~1 minute):
    python experiments/v2/train_v2.py --coins BTC-USD --folds Fold_1 --n-seeds 2

Output per run: experiments/v2/outputs/<fold>/<coin>/seed_<s>/
    model.pth   - FP32 weights
    meta.json   - scalers, smearing factor, training history summary
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn

from config_v2 import (
    BATCH_SIZE, COINS, FEATURES, FOLDS, HIDDEN_SIZE, LEARNING_RATE,
    MAX_EPOCHS, OUT_V2, PATIENCE, SEEDS,
)
from data_v2 import make_fold_data


class VolatilityLSTM(nn.Module):
    def __init__(self, input_size: int = len(FEATURES), hidden: int = HIDDEN_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=1, batch_first=True)
        self.output_layer = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.output_layer(out[:, -1, :])


def run_dir(fold, coin, seed):
    return OUT_V2 / fold / coin / f"seed_{seed}"


def is_done(fold, coin, seed) -> bool:
    d = run_dir(fold, coin, seed)
    return (d / "model.pth").exists() and (d / "meta.json").exists()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(coin: str, fold: str, seed: int) -> str:
    # One CPU thread per run: the model is tiny, so parallel runs
    # (--workers) are far faster than threads, and results are reproducible.
    torch.set_num_threads(1)
    set_seed(seed)
    fd = make_fold_data(coin, fold)

    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xtr, ytr = to_t(fd["X_train"]), to_t(fd["y_train"])
    Xva, yva = to_t(fd["X_val"]), to_t(fd["y_val"])

    model = VolatilityLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)

    best, best_state, wait, history = float("inf"), None, 0, []
    start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(Xtr), generator=generator)
        for i in range(0, len(Xtr), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        history.append(val_loss)
        if val_loss < best:
            best, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    # Smearing factor (log-normal bias correction) from the FP32 model's
    # validation residuals. It is fixed here and reused, unchanged, for
    # every quantized version, so quantization damage is not "re-calibrated".
    with torch.no_grad():
        val_pred = model(Xva).numpy()
    y_s = fd["y_scaler"]
    resid = y_s.inverse(fd["y_val"]) - y_s.inverse(val_pred)
    smear = float(np.mean(np.exp(resid)))

    out = run_dir(fold, coin, seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pth")
    meta = {
        "coin": coin, "fold": fold, "seed": seed,
        "features": FEATURES,
        "x_scaler": fd["x_scaler"].to_dict(),
        "y_scaler": fd["y_scaler"].to_dict(),
        "smear": smear,
        "best_val_mse": best,
        "epochs": len(history),
        "train_windows": len(Xtr), "val_windows": len(Xva), "test_windows": len(fd["X_test"]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": time.perf_counter() - start,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return f"{fold} {coin} seed {seed}: {len(history)} epochs, val MSE {best:.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--coins", nargs="+", default=COINS)
    p.add_argument("--folds", nargs="+", default=list(FOLDS))
    p.add_argument("--n-seeds", type=int, default=len(SEEDS))
    p.add_argument("--workers", type=int, default=1,
                   help="parallel training processes (e.g. number of CPU cores - 2)")
    a = p.parse_args()

    jobs = [(c, f, s) for f in a.folds for c in a.coins for s in SEEDS[:a.n_seeds]
            if not is_done(f, c, s)]
    total = len(a.folds) * len(a.coins) * a.n_seeds
    print(f"{total - len(jobs)} of {total} runs already done; training {len(jobs)}")

    if a.workers == 1:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {train_one(*job)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(train_one, *job) for job in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)
    print("Training finished.")


if __name__ == "__main__":
    main()
