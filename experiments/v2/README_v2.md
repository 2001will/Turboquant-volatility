# TurboQuant v2 — corrected experiments

What changed from v1, and why:

| Problem in v1 | Fix in v2 |
|---|---|
| Target = tomorrow's 7-day rolling std, which shares 6 of 7 returns with today's input | Target = **next-day realized volatility from hourly returns of day t+1 only** (no overlap) |
| Only 2023–2024 (723 days), no major crashes | **2019 → Oct 2025** (~2,400 days), includes COVID 2020, LUNA and FTX 2022 |
| Only persistence as baseline | **Persistence + HAR-RV** (the standard finance benchmark) |
| RMSE / MAE only | **+ QLIKE** (standard volatility loss) and **Diebold-Mariano tests** |
| Plain FWHT | **+ Randomized FWHT** (random sign flips, as in QuIP# / QuaRot) |
| 3 folds × 60 test days | **4 folds × 1 year** of test days |

Your v1 files are not touched. Everything new lives in `experiments/v2/`,
`data/v2/`, `experiments/v2/outputs/` and `experiments/v2/results/`.

---

## 0. Put the folder in your project

Copy the `v2` folder into your project's `experiments` folder so you have:

```
your-project/
├── data/
├── src/
└── experiments/
    ├── walk_forward/      (v1, unchanged)
    └── v2/                (new)
```

Open a terminal, go to the **project root** and activate your venv:

```bash
cd ~/path/to/your-project
source venv/bin/activate        # or whatever your venv is called
python -c "import torch, pandas, scipy, matplotlib, requests; print('ready')"
```

All commands below are run from the project root.

## 1. Download hourly data (~10–20 min, needs internet)

```bash
python experiments/v2/download_hourly.py
```
"not available" lines for early months of SOL (listed Aug 2020) are normal.

## 2. Build the realized-volatility dataset (~1 min)

```bash
python experiments/v2/build_rv_dataset.py
```
You should see ~2,400 days per coin (SOL ~1,850).

## 3. Train — quick test first (~1 min)

```bash
python experiments/v2/train_v2.py --coins BTC-USD --folds Fold_1 --n-seeds 2
```

If that works, train everything (400 models, resumable — if it stops,
just run the same command again and it continues where it left off):

```bash
python experiments/v2/train_v2.py --workers 6
```
`--workers` = how many models train in parallel. Use about
(number of CPU cores − 2). On a Mac check cores with `sysctl -n hw.ncpu`.

To keep it running after you close the terminal:
```bash
nohup python experiments/v2/train_v2.py --workers 6 > train_log.txt 2>&1 &
tail -f train_log.txt          # watch progress, Ctrl+C stops watching (not training)
```

## 4. Quantize + evaluate (~5–15 min)

```bash
python experiments/v2/evaluate_v2.py
```

## 5. See the results

```bash
python experiments/v2/analyze_v2.py
open experiments/v2/results/figure_qlike_vs_bits.png      # Mac
```

The terminal prints six tables; they are also saved as CSV in
`experiments/v2/results/`:

| File | Question it answers |
|---|---|
| `table1_accuracy_storage.csv` | How accurate is each version, and how small? |
| `table2_lstm_vs_baselines.csv` | **Does the FP32 LSTM beat HAR and persistence?** (check this first) |
| `table3_rotation_vs_direct.csv` | Does FWHT / RFWHT beat direct quantization at 4, 3, 2 bits? (Wilcoxon + Holm) |
| `table4_dm_counts.csv` | In how many coin-folds is the difference significant (DM test)? |
| `table5_stress_regimes.csv` | Damage on normal vs stress days |
| `table6_stress_interaction.csv` | Does the rotation benefit change under stress? |

How to read the key numbers:
- **QLIKE**: lower = better forecast.
- **QLIKE_vs_FP32_%**: how much worse than the full-precision model (0 = no damage).
- **Improvement_Percent > 0** in Table 3: the rotation is better than direct.
- **DM < 0** in Table 2: the LSTM is better than the baseline.

## 5b. Pooled LSTM (one model trained on all 5 coins)

Same steps, but with `TQ_VARIANT=pooled` in front. Results go to separate
folders (`outputs_pooled/`, `results_pooled/`), so nothing is overwritten.

```bash
TQ_VARIANT=pooled python experiments/v2/train_pooled_v2.py --folds Fold_1 --n-seeds 2   # quick test
TQ_VARIANT=pooled caffeinate -i python experiments/v2/train_pooled_v2.py --workers 6     # all 80 runs
TQ_VARIANT=pooled python experiments/v2/evaluate_v2.py
TQ_VARIANT=pooled python experiments/v2/analyze_v2.py
python experiments/v2/compare_variants.py      # per-coin vs pooled vs HAR
```

## 6. Raspberry Pi 5 benchmark

Copy the whole project (with `data/v2` and `experiments/v2/outputs`) to the Pi,
e.g. from the Mac:
```bash
rsync -av --exclude venv ~/path/to/your-project/ pi@<pi-ip>:~/your-project/
```
On the Pi (inside its venv, with torch, numpy, pandas, scipy installed):
```bash
pinctrl FAN_PWM op dl                       # fan full speed
python experiments/v2/bench_pi_v2.py --fold Fold_4 --coin BTC-USD --seed 42
vcgencmd get_throttled                      # 0x0 = no throttling happened
pinctrl FAN_PWM a0                          # fan back to automatic
```
Results: `experiments/v2/results/edge_benchmark_summary_*.csv`.

---

## Notes for the methods section

- **Target**: RV_{t+1} = sqrt(Σ r²_h) over the hourly log returns of day t+1 (UTC),
  scaled by 24/n when a few hours are missing; days with < 20 hourly returns dropped.
- **Model**: 1-layer LSTM, 32 hidden units, 6 inputs, 14-day window; trained on log RV
  with MSE; early stopping on a 120-day validation window; CPU, 1 thread, seeded.
- **Back-transform**: exp(prediction) × smearing factor estimated once from the FP32
  model's validation residuals and reused unchanged for all quantized versions.
- **HAR-RV**: OLS in logs on daily / weekly (7d) / monthly (30d) RV, fitted on all data
  before the test year, same smearing correction.
- **Quantization**: symmetric per-block (128 weights) absmax scaling, weights only, biases
  FP32. RFWHT signs come from a stored integer seed (regenerated on load).
- **Statistics**: unit = coin-fold (20 units), seeds averaged within a unit; Wilcoxon
  signed-rank with Holm correction; DM test with Harvey-Leybourne-Newbold correction.
- **Stress**: origin day's RV above the 90th percentile of that coin's training RV.
