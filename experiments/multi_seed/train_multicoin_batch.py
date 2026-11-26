import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments" / "multi_seed"
SEED_FILE = BASE / "multicoin_seeds.json"
TRAIN_SCRIPT = BASE / "lstm_multicoin.py"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--coin",
    required=True,
    choices=["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD"],
)
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Show planned training jobs without executing them.",
)
args = parser.parse_args()

seeds = json.loads(SEED_FILE.read_text())

assert len(seeds) == 20
assert len(set(seeds)) == 20

def completed(seed):
    folder = BASE / "outputs_multicoin" / args.coin / f"seed_{seed}"

    required = [
        folder / "models/lstm_baseline.pth",
        folder / "models/lstm_scaler.pkl",
        folder / "results/lstm_results.csv",
        folder / "results/lstm_predictions.csv",
        folder / "results/lstm_metadata.json",
    ]

    return all(
        path.is_file() and path.stat().st_size > 0
        for path in required
    )

print(f"\nMULTICOIN TRAINING: {args.coin}", flush=True)
print("=" * 50, flush=True)

for index, seed in enumerate(seeds, start=1):
    if completed(seed):
        print(
            f"[{index}/20] Seed {seed}: SKIPPED (already completed)",
            flush=True,
        )
        continue

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--coin",
        args.coin,
        "--seed",
        str(seed),
    ]

    if args.dry_run:
        print(
            f"[{index}/20] Seed {seed}: WOULD TRAIN",
            flush=True,
        )
        continue

    print(
        f"\n[{index}/20] Training seed {seed}...",
        flush=True,
    )

    subprocess.run(
        command,
        cwd=ROOT,
        check=True,
    )

    if not completed(seed):
        raise RuntimeError(
            f"Seed {seed} finished without all required output files."
        )

    print(
        f"[{index}/20] Seed {seed}: VERIFIED",
        flush=True,
    )

print("\nBatch processing completed.", flush=True)
