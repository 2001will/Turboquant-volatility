import sys
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]

TRAIN_SCRIPT = (
    ROOT / "experiments/walk_forward/lstm_walk_forward.py"
)

OUTPUT_ROOT = ROOT / "experiments/walk_forward/outputs"

LOG_PATH = (
    ROOT / "experiments/walk_forward/training_log.txt"
)

COINS = [
    "BTC-USD", "ETH-USD", "SOL-USD",
    "XRP-USD", "DOGE-USD",
]

SEEDS = [
    42, 101, 123, 202, 303,
    404, 505, 606, 707, 808,
    909, 1010, 1111, 1212, 1313,
    1414, 1515, 2024, 3407, 7777,
]

FOLDS = [
    ("Fold_1", 420, 480, 540),
    ("Fold_2", 480, 540, 600),
    ("Fold_3", 540, 600, 660),
]

REQUIRED = [
    "models/lstm_baseline.pth",
    "models/lstm_scaler.pkl",
    "results/lstm_results.csv",
    "results/lstm_predictions.csv",
    "results/lstm_training_history.csv",
    "results/lstm_metadata.json",
    "figures/lstm_forecast.png",
    "figures/lstm_training_loss.png",
]

def log(message):
    line = f"{datetime.now().isoformat()} | {message}"
    print(line, flush=True)

    with LOG_PATH.open("a") as f:
        f.write(line + "\\n")

def complete(folder):
    return all(
        (folder / name).is_file()
        and (folder / name).stat().st_size > 0
        for name in REQUIRED
    )

def main():
    total = len(FOLDS) * len(COINS) * len(SEEDS)
    completed = 0
    skipped = 0
    trained = 0

    for fold, train_end, val_end, test_end in FOLDS:
        for coin in COINS:
            for seed in SEEDS:

                folder = (
                    OUTPUT_ROOT / fold / coin
                    / f"seed_{seed}"
                )

                label = f"{fold} | {coin} | seed {seed}"

                if complete(folder):
                    skipped += 1
                    completed += 1
                    log(f"SKIPPED {label} ({completed}/{total})")
                    continue

                log(f"START {label}")

                command = [
                    sys.executable,
                    str(TRAIN_SCRIPT),
                    "--coin", coin,
                    "--seed", str(seed),
                    "--fold", fold,
                    "--train-end", str(train_end),
                    "--validation-end", str(val_end),
                    "--test-end", str(test_end),
                ]

                result = subprocess.run(
                    command,
                    cwd=ROOT,
                )

                if result.returncode != 0:
                    log(f"FAILED {label}")
                    raise SystemExit(result.returncode)

                if not complete(folder):
                    log(f"INCOMPLETE {label}")
                    raise SystemExit(1)

                trained += 1
                completed += 1

                log(
                    f"COMPLETED {label} "
                    f"({completed}/{total})"
                )

    log(f"Total completed: {completed}/{total}")
    log(f"Previously completed: {skipped}")
    log(f"Newly trained: {trained}")
    log("WALK-FORWARD TRAINING FINISHED")

if __name__ == "__main__":
    main()
