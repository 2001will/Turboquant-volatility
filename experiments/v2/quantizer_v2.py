"""
Blockwise low-bit weight quantization with three methods:

  Direct : quantize each 128-weight block as it is
  FWHT   : rotate the block with an orthonormal Walsh-Hadamard
           transform, quantize, rotate back when loading   (your v1 method)
  RFWHT  : flip the signs of the block with a seeded random +-1
           vector first, THEN apply the FWHT (the randomized Hadamard
           transform used by QuIP# / QuaRot). Only one integer seed is
           stored; the signs are regenerated at load time.

Weights are stored as packed b-bit codes + one float32 scale per block.
1-D tensors (biases) stay float32. Written in NumPy, so it runs on the
Raspberry Pi without any special kernels.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"TQV2"
BLOCK_SIZE = 128


# ------------------------------------------------------------------ FWHT
def fwht(x: np.ndarray) -> np.ndarray:
    """Orthonormal fast Walsh-Hadamard transform (its own inverse)."""
    x = np.asarray(x, dtype=np.float64).copy()
    n = x.size
    if n == 0 or n & (n - 1):
        raise ValueError("FWHT length must be a power of two")
    h = 1
    while h < n:
        x = x.reshape(-1, 2 * h)
        left, right = x[:, :h].copy(), x[:, h:].copy()
        x[:, :h], x[:, h:] = left + right, left - right
        x = x.reshape(-1)
        h *= 2
    return x / np.sqrt(n)


def next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def random_signs(seed: int, tensor_index: int, block_index: int, n: int) -> np.ndarray:
    rng = np.random.default_rng([seed, tensor_index, block_index])
    return rng.choice(np.array([-1.0, 1.0]), size=n)


# -------------------------------------------------------- bit packing
def pack_codes(codes: np.ndarray, bits: int) -> bytes:
    codes = np.asarray(codes, dtype=np.uint64)
    out, buf, used = bytearray(), 0, 0
    for c in codes:
        buf |= int(c) << used
        used += bits
        while used >= 8:
            out.append(buf & 0xFF)
            buf >>= 8
            used -= 8
    if used:
        out.append(buf & 0xFF)
    return bytes(out)


def unpack_codes(data: bytes, count: int, bits: int) -> np.ndarray:
    out = np.empty(count, dtype=np.int64)
    buf, used, k, mask = 0, 0, 0, (1 << bits) - 1
    for byte in data:
        buf |= byte << used
        used += 8
        while used >= bits and k < count:
            out[k] = buf & mask
            buf >>= bits
            used -= bits
            k += 1
    if k != count:
        raise ValueError("code count mismatch")
    return out


# ------------------------------------------------- block (de)quantization
def _forward(block, method, seed, ti, bi):
    if method == "Direct":
        return block
    n = next_pow2(block.size)
    padded = np.zeros(n)
    padded[: block.size] = block
    if method == "RFWHT":
        padded *= random_signs(seed, ti, bi, n)
    return fwht(padded)


def _inverse(values, method, seed, ti, bi, length):
    if method == "Direct":
        return values
    restored = fwht(values)
    if method == "RFWHT":
        restored *= random_signs(seed, ti, bi, values.size)
    return restored[:length]


def quantize_state(state: dict[str, np.ndarray], bits: int, method: str,
                   seed: int = 0) -> tuple[bytes, dict]:
    """Return (file bytes, size breakdown)."""
    if method not in ("Direct", "FWHT", "RFWHT"):
        raise ValueError(method)
    qmax = 2 ** (bits - 1) - 1            # symmetric signed levels
    header = {"bits": bits, "method": method, "seed": seed,
              "block": BLOCK_SIZE, "tensors": []}
    payload = bytearray()
    sizes = {"codes": 0, "scales": 0, "fp32": 0}

    for ti, (name, tensor) in enumerate(state.items()):
        arr = np.asarray(tensor, dtype=np.float32)
        info = {"name": name, "shape": list(arr.shape)}
        if arr.ndim < 2:
            raw = arr.astype("<f4").tobytes()
            info.update(kind="fp32", offset=len(payload), nbytes=len(raw))
            payload += raw
            sizes["fp32"] += len(raw)
        else:
            flat = arr.reshape(-1).astype(np.float64)
            codes, scales = [], []
            for bi, start in enumerate(range(0, flat.size, BLOCK_SIZE)):
                values = _forward(flat[start:start + BLOCK_SIZE], method, seed, ti, bi)
                peak = np.abs(values).max()
                scale = peak / qmax if peak > 0 else 1.0
                q = np.clip(np.round(values / scale), -qmax, qmax).astype(np.int64)
                codes.append(q + qmax)
                scales.append(scale)
            packed = pack_codes(np.concatenate(codes), bits)
            scale_bytes = np.asarray(scales, dtype="<f4").tobytes()
            info.update(kind="quant", offset=len(payload),
                        code_bytes=len(packed), scale_bytes=len(scale_bytes))
            payload += packed + scale_bytes
            sizes["codes"] += len(packed)
            sizes["scales"] += len(scale_bytes)
        header["tensors"].append(info)

    head = json.dumps(header, separators=(",", ":")).encode()
    blob = MAGIC + struct.pack("<I", len(head)) + head + bytes(payload)
    sizes["header"] = len(head) + len(MAGIC) + 4
    sizes["total"] = len(blob)
    return blob, sizes


def dequantize(blob: bytes) -> dict[str, np.ndarray]:
    if blob[:4] != MAGIC:
        raise ValueError("not a TQV2 file")
    (hlen,) = struct.unpack("<I", blob[4:8])
    header = json.loads(blob[8:8 + hlen])
    payload = blob[8 + hlen:]
    bits, method, seed, B = header["bits"], header["method"], header["seed"], header["block"]
    qmax = 2 ** (bits - 1) - 1

    state = {}
    for ti, info in enumerate(header["tensors"]):
        shape = info["shape"]
        o = info["offset"]
        if info["kind"] == "fp32":
            state[info["name"]] = np.frombuffer(
                payload[o:o + info["nbytes"]], dtype="<f4").reshape(shape).copy()
            continue
        numel = int(np.prod(shape))
        lengths = [min(B, numel - s) for s in range(0, numel, B)]
        stored = [n if method == "Direct" else next_pow2(n) for n in lengths]
        codes = unpack_codes(payload[o:o + info["code_bytes"]], sum(stored), bits)
        so = o + info["code_bytes"]
        scales = np.frombuffer(payload[so:so + info["scale_bytes"]], dtype="<f4")

        parts, pos = [], 0
        for bi, (n, m) in enumerate(zip(lengths, stored)):
            values = (codes[pos:pos + m] - qmax) * float(scales[bi])
            parts.append(_inverse(values, method, seed, ti, bi, n))
            pos += m
        state[info["name"]] = np.concatenate(parts).astype(np.float32).reshape(shape)
    return state


def fp32_size(state: dict[str, np.ndarray]) -> int:
    """Bytes needed to store every tensor as raw float32 (FP32 reference)."""
    return int(sum(np.asarray(t).size * 4 for t in state.values()))


def save(blob: bytes, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(blob)


def load(path) -> dict[str, np.ndarray]:
    return dequantize(Path(path).read_bytes())
