from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import export_turboquant_4bit_direct as direct
import export_turboquant_4bit as fwht

import json

SEEDS = json.loads(
    (
        ROOT
        / "experiments"
        / "multi_seed"
        / "multicoin_seeds.json"
    ).read_text()
)
BASE = ROOT / "experiments" / "multi_seed" / "outputs_multicoin" / "DOGE-USD"

def verify_state(original, reconstructed):
    assert set(original) == set(reconstructed), "Tensor names differ"

    for name in original:
        assert original[name].shape == reconstructed[name].shape, (
            f"Shape mismatch: {name}"
        )
        assert torch.isfinite(reconstructed[name]).all(), (
            f"Non-finite values: {name}"
        )

for seed in SEEDS:
    folder = BASE / f"seed_{seed}"
    model_path = folder / "models" / "lstm_baseline.pth"
    compressed_dir = folder / "compressed"
    compressed_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    direct_path = compressed_dir / "lstm_4bit_direct_packed.bin"
    fwht_path = compressed_dir / "lstm_4bit_fwht_packed.bin"

    direct.OUTPUT_PATH = direct_path
    fwht.PACKED_PATH = fwht_path

    direct.export_model(state)
    fwht.export_packed_model(state)

    direct_state = direct.load_direct_model(direct_path)
    fwht_state = fwht.load_packed_model(fwht_path)

    verify_state(state, direct_state)
    verify_state(state, fwht_state)

    print(f"\nSeed {seed}")
    print(f"FP32:       {model_path.stat().st_size:,} bytes")
    print(f"Direct 4bit: {direct_path.stat().st_size:,} bytes")
    print(f"FWHT 4bit:   {fwht_path.stat().st_size:,} bytes")
    print("Reconstruction verification: PASSED")

print(f"\nDogecoin compression completed for {len(SEEDS)} seeds.")
