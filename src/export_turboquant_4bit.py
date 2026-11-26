
from pathlib import Path
import json
import math
import struct
import zlib

import numpy as np
import torch

from turboquant_cpu import fwht, inverse_fwht


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "lstm_baseline.pth"

OUTPUT_DIR = ROOT / "edge_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PACKED_PATH = OUTPUT_DIR / "lstm_4bit_fwht_packed.bin"

BITS = 4
BLOCK_SIZE = 128
MAX_INTEGER = 7

# Format: magic + metadata length + JSON metadata + payload
MAGIC = b"TQ4F0001"


# ============================================================
# PACK TWO 4-BIT CODES INTO ONE BYTE
# ============================================================

def pack_4bit(codes):
    codes = np.asarray(codes, dtype=np.uint8).reshape(-1)

    if np.any(codes > 15):
        raise ValueError("Codes must fit in 4 bits.")

    if len(codes) % 2:
        codes = np.append(codes, np.uint8(0))

    low = codes[0::2]
    high = codes[1::2]

    return (low | (high << 4)).astype(np.uint8).tobytes()


def unpack_4bit(packed, count):
    data = np.frombuffer(packed, dtype=np.uint8)

    codes = np.empty(len(data) * 2, dtype=np.uint8)
    codes[0::2] = data & 0x0F
    codes[1::2] = (data >> 4) & 0x0F

    return codes[:count]


# ============================================================
# QUANTIZE ONE BLOCK
# ============================================================

def compress_block(block):
    original_length = block.numel()
    padded_length = 1 << (original_length - 1).bit_length()

    padded = torch.zeros(padded_length, dtype=torch.float32)
    padded[:original_length] = block.to(torch.float32)

    rotated = fwht(padded)

    max_abs = rotated.abs().max().item()

    scale = max_abs / MAX_INTEGER if max_abs > 0 else 1.0

    signed_codes = torch.round(
        rotated / scale
    ).clamp(-MAX_INTEGER, MAX_INTEGER).to(torch.int8)

    # Map signed codes [-7, 7] to unsigned codes [0, 14].
    unsigned_codes = (
        signed_codes.to(torch.int16) + MAX_INTEGER
    ).to(torch.uint8)

    return unsigned_codes.numpy(), float(scale), padded_length


# ============================================================
# COMPRESS STATE DICTIONARY
# ============================================================

def export_packed_model(state_dict):
    metadata = {
        "format": "TQ4F0001",
        "bits": BITS,
        "block_size": BLOCK_SIZE,
        "transform": "FWHT",
        "quantization": "symmetric_signed",
        "max_integer": MAX_INTEGER,
        "tensors": [],
    }

    payload = bytearray()

    for name, tensor in state_dict.items():
        tensor = tensor.detach().cpu().float().contiguous()

        info = {
            "name": name,
            "shape": list(tensor.shape),
            "numel": tensor.numel(),
        }

        # Compress matrix weights; preserve biases in FP32.
        if tensor.ndim >= 2:
            flat = tensor.reshape(-1)
            all_codes = []
            scales = []
            lengths = []

            for start in range(0, flat.numel(), BLOCK_SIZE):
                block = flat[start:start + BLOCK_SIZE]
                codes, scale, padded_length = compress_block(block)

                all_codes.extend(codes.tolist())
                scales.append(scale)
                lengths.append(block.numel())

            packed = pack_4bit(all_codes)
            scale_bytes = np.asarray(
                scales, dtype="<f4"
            ).tobytes()

            info.update({
                "encoding": "4bit_fwht",
                "codes_offset": len(payload),
                "codes_bytes": len(packed),
                "code_count": len(all_codes),
                "scales_offset": len(payload) + len(packed),
                "scales_bytes": len(scale_bytes),
                "block_lengths": lengths,
            })

            payload.extend(packed)
            payload.extend(scale_bytes)

        else:
            raw = tensor.numpy().astype("<f4").tobytes()

            info.update({
                "encoding": "fp32",
                "offset": len(payload),
                "bytes": len(raw),
            })

            payload.extend(raw)

        metadata["tensors"].append(info)

    metadata_bytes = json.dumps(
        metadata, separators=(",", ":")
    ).encode("utf-8")

    with open(PACKED_PATH, "wb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<I", len(metadata_bytes)))
        file.write(metadata_bytes)
        file.write(payload)

    return metadata


# ============================================================
# RELOAD PACKED MODEL
# ============================================================

def load_packed_model(path):
    with open(path, "rb") as file:
        magic = file.read(8)

        if magic != MAGIC:
            raise ValueError("Invalid packed model format.")

        metadata_length = struct.unpack(
            "<I", file.read(4)
        )[0]

        metadata = json.loads(
            file.read(metadata_length).decode("utf-8")
        )

        payload = file.read()

    if metadata.get("bits") != 4:
        raise ValueError("Expected a 4-bit model.")

    state_dict = {}

    for info in metadata["tensors"]:
        name = info["name"]
        shape = info["shape"]

        if info["encoding"] == "fp32":
            start = info["offset"]
            end = start + info["bytes"]

            values = np.frombuffer(
                payload[start:end], dtype="<f4"
            ).copy()

            state_dict[name] = torch.from_numpy(
                values.reshape(shape)
            )
            continue

        code_start = info["codes_offset"]
        code_end = code_start + info["codes_bytes"]

        codes = unpack_4bit(
            payload[code_start:code_end],
            info["code_count"]
        )

        scale_start = info["scales_offset"]
        scale_end = scale_start + info["scales_bytes"]

        scales = np.frombuffer(
            payload[scale_start:scale_end], dtype="<f4"
        ).copy()

        reconstructed_blocks = []
        position = 0

        if len(scales) != len(info["block_lengths"]):
            raise ValueError("Scale/block count mismatch.")

        for block_length, scale in zip(
            info["block_lengths"], scales
        ):
            padded_length = 1 << (block_length - 1).bit_length()

            block_codes = codes[
                position:position + padded_length
            ]
            position += padded_length

            if len(block_codes) != padded_length:
                raise ValueError("Incomplete packed block.")

            signed = torch.tensor(
                block_codes.astype(np.int16) - MAX_INTEGER,
                dtype=torch.float32,
            )

            rotated = signed * float(scale)
            reconstructed = inverse_fwht(rotated)

            reconstructed_blocks.append(
                reconstructed[:block_length]
            )

        if position != len(codes):
            raise ValueError("Unexpected extra codes.")

        flat = torch.cat(reconstructed_blocks)

        if flat.numel() != info["numel"]:
            raise ValueError("Reconstructed size mismatch.")

        state_dict[name] = flat.reshape(shape)

    return state_dict


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("TURBOQUANT-INSPIRED 4-BIT + FWHT EXPORT")
    print("=" * 65)

    original_state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    print("\nExporting packed 4-bit weights...")
    metadata = export_packed_model(original_state)

    print("\nReloading packed model...")
    reconstructed_state = load_packed_model(PACKED_PATH)

    max_difference = 0.0

    for name, original in original_state.items():
        reconstructed = reconstructed_state[name]

        if original.shape != reconstructed.shape:
            raise ValueError(f"Shape mismatch: {name}")

        difference = (
            original.float() - reconstructed.float()
        ).abs().max().item()

        max_difference = max(max_difference, difference)

    original_weight_bytes = sum(
        t.numel() * t.element_size()
        for t in original_state.values()
    )

    packed_file_bytes = PACKED_PATH.stat().st_size

    reduction = (
        1 - packed_file_bytes / original_weight_bytes
    ) * 100

    print("\nRESULTS")
    print("-" * 65)
    print(f"Original raw weights: {original_weight_bytes:,} bytes")
    print(f"Packed file:          {packed_file_bytes:,} bytes")
    print(f"Storage reduction:    {reduction:.2f}%")
    print(f"Maximum weight difference: {max_difference:.8f}")
    print(f"Packed file saved to:\n{PACKED_PATH}")

    print("\nSUCCESS: Packed 4-bit file exported and reloaded.")
    print(
        "Note: Inference will use reconstructed FP32 weights, "
        "not native INT4 computation."
    )


if __name__ == "__main__":
    main()

