"""
Pack ONLY what the Raspberry Pi benchmark needs into one small zip.
Run on the Mac, from the project root:

    TQ_VARIANT=pooled python experiments/v2/make_pi_bundle.py

Creates pi_bundle.zip in the project root containing:
  - experiments/v2/*.py           (the scripts)
  - data/v2/<coin>_rv_daily.csv   (to rebuild the test inputs)
  - the chosen trained models + their quantized files
Nothing in your project is changed.
"""

from __future__ import annotations

import argparse
import zipfile

from config_v2 import COINS, DATA_V2, OUT_V2, ROOT, VARIANT, coin_file

HERE = ROOT / "experiments" / "v2"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold", default="Fold_4")
    p.add_argument("--coin", default="BTC-USD", choices=COINS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 123, 202, 303])
    a = p.parse_args()

    files = sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.md"))
    files.append(DATA_V2 / f"{coin_file(a.coin)}_rv_daily.csv")
    for seed in a.seeds:
        folder = OUT_V2 / a.fold / a.coin / f"seed_{seed}"
        quant = sorted((folder / "quantized").glob("*.tqv2"))
        if not (folder / "model.pth").exists() or len(quant) != 9:
            raise SystemExit(f"Missing model or quantized files in {folder} - "
                             "did you run evaluate_v2.py for this variant?")
        files += [folder / "model.pth", folder / "meta.json", *quant]

    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"Missing: {missing}")

    out = ROOT / "pi_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    size_mb = out.stat().st_size / 1024 ** 2
    print(f"Variant {VARIANT}: {len(files)} files -> {out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
