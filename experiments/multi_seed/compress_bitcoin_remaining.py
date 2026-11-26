from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import export_turboquant_4bit_direct as direct
import export_turboquant_4bit as fwht

BASE = ROOT / "experiments" / "multi_seed"
SEEDS = json.loads(
    (BASE / "multicoin_seeds.json").read_text()
)
OUTPUT = BASE / "outputs_multicoin" / "BTC-USD"


def verify_state(original, reconstructed):
    assert set(original) == set(reconstructed)

    for name in original:
        assert original[name].shape == reconstructed[name].shape
        assert torch.isfinite(reconstructed[name]).all()


print("STEP 34M: BITCOIN 4-BIT COMPRESSION")
print("=" * 60)

for index, seed in enumerate(SEEDS, start=1):
    folder = OUTPUT / f"seed_{seed}"
    model_path = folder / "models/lstm_baseline.pth"
    compressed_dir = folder / "compressed"

    assert model_path.is_file(), f"Missing model: {seed}"

    compressed_dir.mkdir(parents=True, exist_ok=True)

    direct_path = (
        compressed_dir / "lstm_4bit_direct_packed.bin"
    )
    fwht_path = (
        compressed_dir / "lstm_4bit_fwht_packed.bin"
    )

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    if direct_path.exists():
        assert direct_path.stat().st_size > 0
        print(f"[{index}/20] Seed {seed}: Direct SKIPPED")
    else:
        direct.OUTPUT_PATH = direct_path
        direct.export_model(state)
        print(f"[{index}/20] Seed {seed}: Direct CREATED")

    if fwht_path.exists():
        assert fwht_path.stat().st_size > 0
        print(f"[{index}/20] Seed {seed}: FWHT SKIPPED")
    else:
        fwht.PACKED_PATH = fwht_path
        fwht.export_packed_model(state)
        print(f"[{index}/20] Seed {seed}: FWHT CREATED")

    direct_state = direct.load_direct_model(direct_path)
    fwht_state = fwht.load_packed_model(fwht_path)

    verify_state(state, direct_state)
    verify_state(state, fwht_state)

    print(
        f"  FP32={model_path.stat().st_size:,} bytes | "
        f"Direct={direct_path.stat().st_size:,} bytes | "
        f"FWHT={fwht_path.stat().st_size:,} bytes"
    )
    print("  Reconstruction verification: PASSED")

print("\nSTEP 34M: ALL 20 BITCOIN SEEDS VERIFIED")
