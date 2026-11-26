# FWHT-assisted low-bit quantization for cryptocurrency volatility forecasting

Code for the manuscript **"Precision-Dependent Robustness of Hadamard-Rotated Low-Bit
Quantization for Cryptocurrency Volatility Forecasting on Edge Devices"**
(William Kimanzi Kyambo, National Taiwan University of Science and Technology).

The study compares direct, FWHT-rotated and randomized-FWHT (RFWHT) 4-, 3- and 2-bit
post-training weight quantization of LSTM forecasters of next-day realized volatility for
BTC, ETH, SOL, XRP and DOGE (hourly Binance data, 2019 to October 2025), using annual
walk-forward folds, 20 seeds, HAR-RV and persistence benchmarks, and a Raspberry Pi 5
benchmark.

## Repository layout

| Folder | Contents |
| --- | --- |
| `experiments/v2/` | **Final study** (manuscript results): data download, realized-volatility target, training, quantization, evaluation, statistics, mechanism analyses, edge benchmark |
| `experiments/walk_forward/`, `experiments/multi_seed/`, `src/` | Earlier development (v1). Their target overlapped with the inputs and was replaced in v2; kept for transparency only |
| `experiments/v2/results*/` | Summary tables and figures produced by the v2 scripts |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the v2 results

Run from the repository root (see `experiments/v2/README_v2.md` for details):

```bash
python experiments/v2/download_hourly.py          # hourly Binance candles (public archive)
python experiments/v2/build_rv_dataset.py         # daily realized-volatility dataset
python experiments/v2/train_v2.py --workers 6     # per-coin LSTMs (400 models)
TQ_VARIANT=pooled python experiments/v2/train_pooled_v2.py --workers 6   # pooled LSTMs (80)
python experiments/v2/evaluate_v2.py              # quantize + evaluate (per-coin)
TQ_VARIANT=pooled python experiments/v2/evaluate_v2.py
python experiments/v2/analyze_v2.py               # tables + figure (per-coin)
TQ_VARIANT=pooled python experiments/v2/analyze_v2.py
python experiments/v2/compare_variants.py         # per-coin vs pooled vs HAR
python experiments/v2/mechanism_v2.py             # weight statistics
python experiments/v2/preact_v2.py                # gate-level error
python experiments/v2/bias_v2.py                  # forecast direction
python experiments/v2/recalib_v2.py               # recalibration control
TQ_VARIANT=pooled python experiments/v2/bench_pi_v2.py   # edge benchmark (Raspberry Pi 5)
```

Training all 480 models takes about 1.5 CPU-hours on a laptop. Raw data and trained models
are not stored in this repository; the scripts recreate them.

## Data

Hourly spot candles are downloaded from the public Binance data archive
(https://data.binance.vision). No proprietary data are used.

## Citation

If you use this code, please cite the manuscript (citation to be added on publication).

## License

MIT License (see `LICENSE`). Created 2026-11-27.
