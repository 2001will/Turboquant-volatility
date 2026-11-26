"""
Shared configuration for the v2 (corrected-target) experiments.

Everything that several scripts need lives here, so a change
(e.g. the end date or the seeds) only has to be made once.
"""

import os
from pathlib import Path

# experiments/v2/config_v2.py -> project root is two folders up
ROOT = Path(__file__).resolve().parents[2]

DATA_V2 = ROOT / "data" / "v2"

# Which experiment variant the scripts work on:
#   per-coin models (default):   python experiments/v2/evaluate_v2.py
#   pooled model:   TQ_VARIANT=pooled python experiments/v2/evaluate_v2.py
VARIANT = os.environ.get("TQ_VARIANT", "percoin")
if VARIANT not in ("percoin", "pooled"):
    raise ValueError("TQ_VARIANT must be 'percoin' or 'pooled'")
_suffix = "" if VARIANT == "percoin" else f"_{VARIANT}"
OUT_V2 = ROOT / "experiments" / "v2" / f"outputs{_suffix}"
RESULTS_V2 = ROOT / "experiments" / "v2" / f"results{_suffix}"

COINS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD"]

# Data period. Starting in 2019 gives the 2020 COVID crash, the
# May 2022 LUNA collapse and the Nov 2022 FTX collapse.
START_MONTH = "2019-01"
END_MONTH = "2025-10"          # last complete month you download
END_DATE = "2025-10-31"

# Walk-forward folds: each fold tests on one calendar period.
# Training = everything before (validation start).
# Validation = VALIDATION_DAYS immediately before the test start.
FOLDS = {
    "Fold_1": ("2022-01-01", "2022-12-31"),   # LUNA + FTX crashes
    "Fold_2": ("2023-01-01", "2023-12-31"),
    "Fold_3": ("2024-01-01", "2024-12-31"),
    "Fold_4": ("2025-01-01", END_DATE),
}
VALIDATION_DAYS = 120

SEEDS = [
    42, 101, 123, 202, 303, 404, 505, 606, 707, 808,
    909, 1010, 1111, 1212, 1313, 1414, 1515, 2024, 3407, 7777,
]

# Model inputs (all known at the end of day t).
FEATURES = [
    "log_RV_d",     # log realized volatility of day t
    "log_RV_w",     # log of mean RV over days t-6..t   (weekly)
    "log_RV_m",     # log of mean RV over days t-29..t  (monthly)
    "Log_Return",   # close-to-close daily log return
    "Volume_Log",   # log daily volume
    "log_Range",    # log((High - Low) / Close)
]

# Target: log realized volatility of day t+1, computed ONLY from
# the hourly returns of day t+1 -> no overlap with any input.
TARGET = "log_RV_next"

SEQUENCE_LENGTH = 14
HIDDEN_SIZE = 32
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 150
PATIENCE = 20

# Quantization settings
BLOCK_SIZE = 128
BIT_WIDTHS = [4, 3, 2]
METHODS = ["Direct", "FWHT", "RFWHT"]   # RFWHT = randomized FWHT

# Stress regime: previous-day RV above this quantile of the
# training-period RV (computed per coin and fold).
STRESS_QUANTILE = 0.90


def coin_file(coin: str) -> str:
    """BTC-USD -> btc_usd"""
    return coin.lower().replace("-", "_")


def binance_symbol(coin: str) -> str:
    """BTC-USD -> BTCUSDT"""
    return coin.split("-")[0] + "USDT"
