from __future__ import annotations

import math
from dataclasses import dataclass

import torch


BITS = 3
BLOCK_SIZE = 128
QUANTIZATION_LEVELS = 2 ** BITS


@dataclass
class TensorCompressionStats:
    """Compression information for one model tensor."""

    tensor_name: str
    number_of_values: int
    original_bytes: int
    packed_index_bytes: int
    scale_bytes: int
    metadata_bytes: int
    estimated_compressed_bytes: int
    reconstruction_mse: float


def next_power_of_two(value: int) -> int:
    """Return the smallest power of two greater than or equal to value."""

    if value <= 0:
        raise ValueError("Value must be positive.")

    return 1 << (value - 1).bit_length()


def fwht(vector: torch.Tensor) -> torch.Tensor:
    """
    Apply an orthonormal Fast Walsh-Hadamard Transform.

    The last tensor dimension must have a power-of-two length.
    """

    if vector.ndim != 1:
        raise ValueError("FWHT expects a one-dimensional tensor.")

    length = vector.numel()

    if length == 0 or length & (length - 1):
        raise ValueError(
            "FWHT vector length must be a non-zero power of two."
        )

    transformed = vector.clone()
    step = 1

    while step < length:
        reshaped = transformed.reshape(-1, step * 2)

        left = reshaped[:, :step].clone()
        right = reshaped[:, step:].clone()

        reshaped[:, :step] = left + right
        reshaped[:, step:] = left - right

        transformed = reshaped.reshape(-1)
        step *= 2

    return transformed / math.sqrt(length)


def inverse_fwht(vector: torch.Tensor) -> torch.Tensor:
    """
    Invert an orthonormal Walsh-Hadamard transform.

    For the orthonormal Hadamard transform, the forward transform is
    also its inverse.
    """

    return fwht(vector)


def symmetric_quantize_3bit(
    vector: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Quantize a vector using signed 3-bit symmetric quantization.

    Codes range from -3 to 3. Seven signed reconstruction levels are
    used, with one of the eight possible 3-bit codes reserved.
    """

    if vector.numel() == 0:
        raise ValueError("Cannot quantize an empty vector.")

    maximum_absolute_value = vector.abs().max()

    if maximum_absolute_value.item() == 0:
        integer_codes = torch.zeros(
            vector.shape,
            dtype=torch.int8,
        )

        reconstructed = torch.zeros_like(vector)

        return integer_codes, reconstructed, 1.0

    maximum_integer = 3

    scale = (
        maximum_absolute_value
        / maximum_integer
    ).item()

    integer_codes = torch.round(
        vector / scale
    ).clamp(
        -maximum_integer,
        maximum_integer,
    ).to(torch.int8)

    reconstructed = (
        integer_codes.to(torch.float32)
        * scale
    )

    return integer_codes, reconstructed, scale


def compress_block(
    block: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    """
    Rotate, quantize, and reconstruct one block.

    Returns:
        integer_codes
        reconstructed original-domain block
        quantization scale
        padded block length
    """

    original_length = block.numel()
    padded_length = next_power_of_two(original_length)

    padded = torch.zeros(
        padded_length,
        dtype=torch.float32,
    )

    padded[:original_length] = block.to(torch.float32)

    rotated = fwht(padded)

    integer_codes, quantized_rotated, scale = (
        symmetric_quantize_3bit(rotated)
    )

    reconstructed_padded = inverse_fwht(
        quantized_rotated
    )

    reconstructed = reconstructed_padded[
        :original_length
    ]

    return (
        integer_codes,
        reconstructed,
        scale,
        padded_length,
    )


def compress_tensor(
    tensor_name: str,
    tensor: torch.Tensor,
    block_size: int = BLOCK_SIZE,
) -> tuple[torch.Tensor, TensorCompressionStats]:
    """
    Compress and reconstruct one floating-point model tensor.

    The returned tensor remains float32 so PyTorch can run inference.
    The storage estimate represents packed 3-bit indices plus scales
    and minimal metadata.
    """

    if not tensor.is_floating_point():
        return tensor.clone(), TensorCompressionStats(
            tensor_name=tensor_name,
            number_of_values=tensor.numel(),
            original_bytes=tensor.numel() * tensor.element_size(),
            packed_index_bytes=0,
            scale_bytes=0,
            metadata_bytes=0,
            estimated_compressed_bytes=(
                tensor.numel() * tensor.element_size()
            ),
            reconstruction_mse=0.0,
        )

    original = tensor.detach().cpu().to(torch.float32)
    flattened = original.reshape(-1)

    reconstructed_parts: list[torch.Tensor] = []

    total_codes = 0
    number_of_blocks = 0

    for start in range(0, flattened.numel(), block_size):
        block = flattened[
            start:
            start + block_size
        ]

        (
            integer_codes,
            reconstructed_block,
            _scale,
            _padded_length,
        ) = compress_block(block)

        reconstructed_parts.append(
            reconstructed_block
        )

        total_codes += integer_codes.numel()
        number_of_blocks += 1

    reconstructed_flat = torch.cat(
        reconstructed_parts
    )[:flattened.numel()]

    reconstructed_tensor = reconstructed_flat.reshape(
        original.shape
    )

    reconstruction_mse = float(
        torch.mean(
            (original - reconstructed_tensor) ** 2
        ).item()
    )

    original_bytes = (
        original.numel()
        * original.element_size()
    )

    # Three bits per quantization code.
    packed_index_bytes = math.ceil(
        total_codes * BITS / 8
    )

    # One float32 scale per block.
    scale_bytes = number_of_blocks * 4

    # Minimal block-length metadata: one uint16 per block.
    metadata_bytes = number_of_blocks * 2

    estimated_compressed_bytes = (
        packed_index_bytes
        + scale_bytes
        + metadata_bytes
    )

    stats = TensorCompressionStats(
        tensor_name=tensor_name,
        number_of_values=original.numel(),
        original_bytes=original_bytes,
        packed_index_bytes=packed_index_bytes,
        scale_bytes=scale_bytes,
        metadata_bytes=metadata_bytes,
        estimated_compressed_bytes=estimated_compressed_bytes,
        reconstruction_mse=reconstruction_mse,
    )

    return reconstructed_tensor, stats


def compress_state_dict(
    state_dict: dict[str, torch.Tensor],
    block_size: int = BLOCK_SIZE,
    compress_biases: bool = False,
) -> tuple[
    dict[str, torch.Tensor],
    list[TensorCompressionStats],
]:
    """
    Compress a PyTorch state dictionary.

    By default, matrix weights are compressed while one-dimensional
    bias vectors remain in float32.
    """

    reconstructed_state: dict[str, torch.Tensor] = {}
    all_stats: list[TensorCompressionStats] = []

    for tensor_name, tensor in state_dict.items():
        should_compress = (
            tensor.is_floating_point()
            and (
                tensor.ndim >= 2
                or compress_biases
            )
        )

        if should_compress:
            reconstructed_tensor, stats = compress_tensor(
                tensor_name=tensor_name,
                tensor=tensor,
                block_size=block_size,
            )

            reconstructed_state[tensor_name] = (
                reconstructed_tensor.to(tensor.dtype)
            )

        else:
            reconstructed_state[tensor_name] = (
                tensor.detach().cpu().clone()
            )

            original_bytes = (
                tensor.numel()
                * tensor.element_size()
            )

            stats = TensorCompressionStats(
                tensor_name=tensor_name,
                number_of_values=tensor.numel(),
                original_bytes=original_bytes,
                packed_index_bytes=0,
                scale_bytes=0,
                metadata_bytes=0,
                estimated_compressed_bytes=original_bytes,
                reconstruction_mse=0.0,
            )

        all_stats.append(stats)

    return reconstructed_state, all_stats
