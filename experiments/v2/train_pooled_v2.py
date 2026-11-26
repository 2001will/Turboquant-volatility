"""
Pooled LSTM: ONE model per fold and seed, trained on all 5 coins together.

    TQ_VARIANT=pooled python experiments/v2/train_pooled_v2.py --workers 6

Quick test (1 fold, 2 seeds):
    TQ_VARIANT=pooled python experiments/v2/train_pooled_v2.py --folds Fold_1 --n-seeds 2

Why: a per-coin model sees little data (e.g. SOL has only ~300 training
days before 2022). Pooling gives the network 5x more examples of
volatility dynamics. Each coin keeps its OWN feature/target scaling
(fitted on its own training period), so all coins are on a comparable
scale and no future information is used.

Same architecture, inputs, splits and training settings as train_v2.py.
The trained model is saved once per coin folder (with that coin's scalers
and smearing factor), so evaluate_v2.py and analyze_v2.py work unchanged
when run with TQ_VARIANT=pooled.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn

from config_v2 import (
    BATCH_SIZE, COINS, FEATURES, FOLDS, LEARNING_RATE, MAX_EPOCHS,
    PATIENCE, SEEDS, VARIANT,
)
from data_v2 import make_fold_data
from train_v2 import VolatilityLSTM, is_done, run_dir, set_seed


def train_pooled(fold: str, seed: int) -> str:
    torch.set_num_threads(1)
    set_seed(seed)
    fds = {coin: make_fold_data(coin, fold) for coin in COINS}

    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xtr = to_t(np.concatenate([fds[c]["X_train"] for c in COINS]))
    ytr = to_t(np.concatenate([fds[c]["y_train"] for c in COINS]))
    Xva = to_t(np.concatenate([fds[c]["X_val"] for c in COINS]))
    yva = to_t(np.concatenate([fds[c]["y_val"] for c in COINS]))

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
    seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    model.eval()
    for coin in COINS:
        fd = fds[coin]
        with torch.no_grad():
            val_pred = model(to_t(fd["X_val"])).numpy()
        y_s = fd["y_scaler"]
        smear = float(np.mean(np.exp(y_s.inverse(fd["y_val"]) - y_s.inverse(val_pred))))

        out = run_dir(fold, coin, seed)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, out / "model.pth")
        meta = {
            "variant": "pooled", "coin": coin, "fold": fold, "seed": seed,
            "features": FEATURES,
            "x_scaler": fd["x_scaler"].to_dict(),
            "y_scaler": fd["y_scaler"].to_dict(),
            "smear": smear,
            "best_val_mse_pooled": best,
            "epochs": len(history),
            "train_windows_pooled": len(Xtr), "val_windows_pooled": len(Xva),
            "test_windows": len(fd["X_test"]),
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_seconds": seconds,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return f"{fold} seed {seed}: {len(history)} epochs, pooled val MSE {best:.4f}, {seconds:.0f}s"


def main() -> None:
    if VARIANT != "pooled":
        raise SystemExit("Run with TQ_VARIANT=pooled in front of the command, e.g.\n"
                         "  TQ_VARIANT=pooled python experiments/v2/train_pooled_v2.py")
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="+", default=list(FOLDS))
    p.add_argument("--n-seeds", type=int, default=len(SEEDS))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()

    jobs = [(f, s) for f in a.folds for s in SEEDS[:a.n_seeds]
            if not all(is_done(f, c, s) for c in COINS)]
    total = len(a.folds) * a.n_seeds
    print(f"{total - len(jobs)} of {total} pooled runs already done; training {len(jobs)}")

    if a.workers == 1:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {train_pooled(*job)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(train_pooled, *job) for job in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)
    print("Pooled training finished.")


if __name__ == "__main__":
    main()
