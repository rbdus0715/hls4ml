"""OCP Microscaling (MX) block quantization and weight packing for hls4ml."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from hls4ml.model.types import MxRoundingMode, MxfpPrecisionType


class MxfpPackedElement(NamedTuple):
    scale: int
    mantissa: float


def _mx_max_exponent(values: np.ndarray) -> int:
    """Largest unbiased exponent among finite non-zero values in a block."""
    max_exp = -math.inf
    for val in np.nditer(values):
        v = float(val)
        if v == 0.0 or not math.isfinite(v):
            continue
        max_exp = max(max_exp, math.frexp(abs(v))[1] - 1)
    if not math.isfinite(max_exp):
        return 0
    exp_max = 127
    exp_min = -128
    return int(max(exp_min, min(exp_max, max_exp)))


def _quantize_mantissa(
    value: float,
    shared_exp: int,
    mant_bits: int,
    rounding_mode: MxRoundingMode,
) -> float:
    """Return mantissa in fixed-point units before applying shared exponent."""
    if value == 0.0 or not math.isfinite(value):
        return 0.0
    scaled = value / (2.0**shared_exp)
    if rounding_mode == MxRoundingMode.RCEIL:
        scaled = math.copysign(math.ceil(abs(scaled) - 1e-12), scaled)
    elif rounding_mode == MxRoundingMode.RFLOOR:
        scaled = math.copysign(math.floor(abs(scaled) + 1e-12), scaled)
    else:
        scaled = round(scaled)
    elem_max = (2.0 - 2.0 ** (-mant_bits))
    return max(-elem_max, min(elem_max, scaled))


def pack_mxfp_array(data: np.ndarray, precision: MxfpPrecisionType) -> tuple[np.ndarray, list[MxfpPackedElement]]:
    """
    Block-wise MX pack.

    Returns:
        decoded: float array of fully decoded values (for reference / Keras compare)
        packed: one entry per element with (block scale, mantissa) for C++ brace init
    """
    arr = np.asarray(data, dtype=np.float64)
    flat = arr.reshape(-1)
    block = precision.block_size
    packed: list[MxfpPackedElement] = []
    decoded = np.zeros_like(flat)

    for start in range(0, flat.size, block):
        end = min(start + block, flat.size)
        block_vals = flat[start:end]
        shared_exp = _mx_max_exponent(block_vals)
        for i, val in enumerate(block_vals):
            mant = _quantize_mantissa(
                float(val),
                shared_exp,
                precision.mant_bits,
                precision.rounding_mode,
            )
            packed.append(MxfpPackedElement(scale=shared_exp, mantissa=mant))
            decoded[start + i] = mant * (2.0**shared_exp)

    return decoded.reshape(arr.shape), packed


def quantize_to_mxfp(data, precision: MxfpPrecisionType):
    """Return decoded float weights after MX block quantization."""
    decoded, _ = pack_mxfp_array(data, precision)
    return decoded


def quantize_weights_for_precision(data, precision):
    """Return weight array after quantization; attach MX pack metadata on precision type."""
    if isinstance(precision, MxfpPrecisionType):
        decoded, packed = pack_mxfp_array(data, precision)
        precision._mxfp_packed = packed  # noqa: SLF001 — consumed by WeightVariable
        return decoded
    return data


def mxfp_cpp_initializer(elem: MxfpPackedElement, mant_fmt: str = '{:.12e}') -> str:
    """C++ brace-init fragment for one mxfp struct: {scale, mantissa}."""
    return f'{{{elem.scale}, {mant_fmt.format(elem.mantissa)}}}'


def suggested_accum_type(
    weight_precision: MxfpPrecisionType,
    data_width: int = 16,
    data_int: int = 6,
    margin_bits: int = 2,
):
    """Suggest a wider ap_fixed accum type string for MX layers."""
    total_w = weight_precision.width * 2 + data_width + margin_bits
    total_i = weight_precision.integer + data_int + margin_bits
    return f'fixed<{total_w},{total_i}>'
