
from pathlib import Path
import sys
import json
import struct

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from turboquant_cpu import fwht, inverse_fwht

BLOCK_SIZE = 128
MAGIC = b"TQMB0001"


def pack_codes(codes, bits):
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)

    if bits not in (2, 3, 4):
        raise ValueError("Unsupported bit width")

    if np.any(codes < 0) or np.any(codes >= 2**bits):
        raise ValueError("Invalid quantization codes")

    output = bytearray()
    buffer = 0
    occupied = 0

    for code in codes:
        buffer |= int(code) << occupied
        occupied += bits

        while occupied >= 8:
            output.append(buffer & 255)
            buffer >>= 8
            occupied -= 8

    if occupied:
        output.append(buffer & 255)

    return bytes(output)


def unpack_codes(packed, count, bits):
    if bits not in (2, 3, 4):
        raise ValueError("Unsupported bit width")

    expected = (count * bits + 7) // 8

    if len(packed) != expected:
        raise ValueError("Packed length mismatch")

    output = []
    buffer = 0
    occupied = 0
    mask = (1 << bits) - 1

    for byte in packed:
        buffer |= byte << occupied
        occupied += 8

        while occupied >= bits and len(output) < count:
            output.append(buffer & mask)
            buffer >>= bits
            occupied -= bits

    if len(output) != count:
        raise ValueError("Code count mismatch")

    return np.asarray(output, dtype=np.uint8)


def compress_block(block, bits, method):
    maximum_integer = 2**(bits - 1) - 1

    block = block.detach().cpu().float()
    length = block.numel()

    if method == "FWHT":
        padded_length = 1 << (length - 1).bit_length()
        padded = torch.zeros(padded_length)
        padded[:length] = block
        values = fwht(padded)

    elif method == "Direct":
        values = block

    else:
        raise ValueError("Unsupported method")

    maximum = values.abs().max().item()

    scale = (
        maximum / maximum_integer
        if maximum > 0 else 1.0
    )

    signed = torch.round(values / scale).clamp(
        -maximum_integer, maximum_integer
    ).to(torch.int8)

    codes = (
        signed.to(torch.int16) + maximum_integer
    ).to(torch.uint8)

    return codes.numpy(), float(scale)


def export_model(state, path, bits, method):
    if bits not in (2, 3, 4):
        raise ValueError("Unsupported bit width")

    if method not in ("Direct", "FWHT"):
        raise ValueError("Unsupported method")

    metadata = {
        "bits": bits,
        "method": method,
        "block_size": BLOCK_SIZE,
        "tensors": []
    }

    payload = bytearray()

    for name, tensor in state.items():
        tensor = tensor.detach().cpu().float().contiguous()

        info = {
            "name": name,
            "shape": list(tensor.shape),
            "numel": tensor.numel()
        }

        if tensor.ndim >= 2:
            flat = tensor.reshape(-1)
            codes, scales, lengths = [], [], []

            for start in range(0, flat.numel(), BLOCK_SIZE):
                block = flat[start:start + BLOCK_SIZE]

                block_codes, scale = compress_block(
                    block, bits, method
                )

                codes.extend(block_codes.tolist())
                scales.append(scale)
                lengths.append(block.numel())

            packed = pack_codes(codes, bits)

            scale_bytes = np.asarray(
                scales, dtype="<f4"
            ).tobytes()

            info.update({
                "encoding": "quantized",
                "codes_offset": len(payload),
                "codes_bytes": len(packed),
                "code_count": len(codes),
                "scales_offset": len(payload) + len(packed),
                "scales_bytes": len(scale_bytes),
                "block_lengths": lengths
            })

            payload.extend(packed)
            payload.extend(scale_bytes)

        else:
            raw = tensor.numpy().astype("<f4").tobytes()

            info.update({
                "encoding": "fp32",
                "offset": len(payload),
                "bytes": len(raw)
            })

            payload.extend(raw)

        metadata["tensors"].append(info)

    header = json.dumps(
        metadata, separators=(",", ":")
    ).encode("utf-8")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("xb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<I", len(header)))
        file.write(header)
        file.write(payload)


def load_model(path):
    with Path(path).open("rb") as file:
        if file.read(8) != MAGIC:
            raise ValueError("Invalid model format")

        length = struct.unpack("<I", file.read(4))[0]
        metadata = json.loads(file.read(length))
        payload = file.read()

    bits = metadata["bits"]
    method = metadata["method"]
    maximum_integer = 2**(bits - 1) - 1

    state = {}

    for info in metadata["tensors"]:
        name = info["name"]
        shape = info["shape"]

        if info["encoding"] == "fp32":
            start = info["offset"]
            end = start + info["bytes"]

            values = np.frombuffer(
                payload[start:end], dtype="<f4"
            ).copy()

            state[name] = torch.from_numpy(
                values.reshape(shape)
            )
            continue

        start = info["codes_offset"]
        end = start + info["codes_bytes"]

        codes = unpack_codes(
            payload[start:end],
            info["code_count"],
            bits
        )

        start = info["scales_offset"]
        end = start + info["scales_bytes"]

        scales = np.frombuffer(
            payload[start:end], dtype="<f4"
        ).copy()

        blocks = []
        position = 0

        assert len(scales) == len(info["block_lengths"])

        for length, scale in zip(
            info["block_lengths"], scales
        ):
            count = (
                1 << (length - 1).bit_length()
                if method == "FWHT" else length
            )

            block_codes = codes[position:position + count]
            position += count

            assert len(block_codes) == count

            values = torch.tensor(
                block_codes.astype(np.int16) - maximum_integer,
                dtype=torch.float32
            ) * float(scale)

            if method == "FWHT":
                values = inverse_fwht(values)[:length]

            blocks.append(values)

        assert position == len(codes)

        flat = torch.cat(blocks)

        assert flat.numel() == info["numel"]

        state[name] = flat.reshape(shape)

    return state
