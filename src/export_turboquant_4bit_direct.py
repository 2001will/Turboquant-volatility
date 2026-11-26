
from pathlib import Path
import json
import struct

import numpy as np
import torch

from export_turboquant_4bit import pack_4bit, unpack_4bit

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "lstm_baseline.pth"
OUTPUT_PATH = ROOT / "edge_models" / "lstm_4bit_direct_packed.bin"

MAGIC = b"TQ4D0001"
BLOCK_SIZE = 128
MAX_INTEGER = 7


def compress_block(block):
    maximum = block.abs().max().item()
    scale = maximum / MAX_INTEGER if maximum > 0 else 1.0

    signed_codes = torch.round(
        block / scale
    ).clamp(-MAX_INTEGER, MAX_INTEGER).to(torch.int8)

    unsigned_codes = (
        signed_codes.to(torch.int16) + MAX_INTEGER
    ).to(torch.uint8)

    return unsigned_codes.numpy(), float(scale)


def export_model(state_dict):
    metadata = {
        "format": "TQ4D0001",
        "bits": 4,
        "block_size": BLOCK_SIZE,
        "transform": "none",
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

        if tensor.ndim >= 2:
            flat = tensor.reshape(-1)
            codes = []
            scales = []
            lengths = []

            for start in range(0, flat.numel(), BLOCK_SIZE):
                block = flat[start:start + BLOCK_SIZE]
                block_codes, scale = compress_block(block)

                codes.extend(block_codes.tolist())
                scales.append(scale)
                lengths.append(block.numel())

            packed = pack_4bit(codes)
            scale_bytes = np.asarray(
                scales, dtype="<f4"
            ).tobytes()

            info.update({
                "encoding": "4bit_direct",
                "codes_offset": len(payload),
                "codes_bytes": len(packed),
                "code_count": len(codes),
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

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "wb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<I", len(metadata_bytes)))
        file.write(metadata_bytes)
        file.write(payload)


def load_direct_model(path):
    with open(path, "rb") as file:
        if file.read(8) != MAGIC:
            raise ValueError("Invalid direct 4-bit file.")

        metadata_length = struct.unpack(
            "<I", file.read(4)
        )[0]

        metadata = json.loads(
            file.read(metadata_length).decode("utf-8")
        )

        payload = file.read()

    state_dict = {}

    for info in metadata["tensors"]:
        name = info["name"]
        shape = info["shape"]

        if info["encoding"] == "fp32":
            start = info["offset"]
            end = start + info["bytes"]

            array = np.frombuffer(
                payload[start:end], dtype="<f4"
            ).copy()

            state_dict[name] = torch.from_numpy(
                array.reshape(shape)
            )
            continue

        start = info["codes_offset"]
        end = start + info["codes_bytes"]

        codes = unpack_4bit(
            payload[start:end],
            info["code_count"],
        )

        scale_start = info["scales_offset"]
        scale_end = scale_start + info["scales_bytes"]

        scales = np.frombuffer(
            payload[scale_start:scale_end],
            dtype="<f4",
        ).copy()

        if len(scales) != len(info["block_lengths"]):
            raise ValueError("Scale/block mismatch.")

        blocks = []
        position = 0

        for length, scale in zip(
            info["block_lengths"], scales
        ):
            block_codes = codes[position:position + length]
            position += length

            signed = torch.tensor(
                block_codes.astype(np.int16) - MAX_INTEGER,
                dtype=torch.float32,
            )

            blocks.append(signed * float(scale))

        if position != len(codes):
            raise ValueError("Unexpected code count.")

        flat = torch.cat(blocks)

        if flat.numel() != info["numel"]:
            raise ValueError("Reconstructed tensor size mismatch.")

        state_dict[name] = flat.reshape(shape)

    return state_dict


def main():
    print("=" * 65)
    print("TURBOQUANT-INSPIRED DIRECT 4-BIT EXPORT")
    print("=" * 65)

    original = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    export_model(original)

    reconstructed = load_direct_model(OUTPUT_PATH)

    max_difference = max(
        (
            original[name].float()
            - reconstructed[name].float()
        ).abs().max().item()
        for name in original
    )

    raw_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in original.values()
    )

    packed_bytes = OUTPUT_PATH.stat().st_size

    print(f"Raw FP32 weights: {raw_bytes:,} bytes")
    print(f"Packed direct 4-bit: {packed_bytes:,} bytes")
    print(
        f"Storage reduction: "
        f"{(1 - packed_bytes / raw_bytes) * 100:.2f}%"
    )
    print(f"Maximum weight difference: {max_difference:.8f}")
    print(f"Saved to: {OUTPUT_PATH}")
    print("EXPORT AND RELOAD SUCCESSFUL")


if __name__ == "__main__":
    main()

