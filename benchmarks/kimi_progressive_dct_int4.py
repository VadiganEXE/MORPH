"""Progressive DCT equations with groupwise signed-int4 coefficient storage.

Selected spectral coefficients are quantized to signed 4-bit linear values
with one FP16 scale per group of 32. The remaining 5% residual corrections
are retained as FP32.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from kimi_real_weights import BUNDLE, LAYERS_AND_PROJECTIONS, REPO, decode_mxfp4
from huggingface_hub import hf_hub_download
from safetensors import safe_open


COVERAGE = (0.05, 0.10, 0.20, 0.50, 0.70, 0.85, 0.95)
RESIDUAL_BUDGET = 0.05
ERROR_LIMIT = 0.05
TILE = 256
GROUP_SIZE = 32
CODEBOOK = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dct_matrix(n: int) -> torch.Tensor:
    frequency = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    position = torch.arange(n, dtype=torch.float32).unsqueeze(0)
    basis = torch.cos(math.pi * (2.0 * position + 1.0) * frequency / (2.0 * n))
    basis[0] *= math.sqrt(1.0 / n)
    basis[1:] *= math.sqrt(2.0 / n)
    return basis


def quantize_int4_linear(values: torch.Tensor) -> tuple[torch.Tensor, int]:
    flat = values.float().reshape(-1)
    padded_count = math.ceil(flat.numel() / GROUP_SIZE) * GROUP_SIZE
    padded = torch.zeros(padded_count, dtype=torch.float32)
    padded[:flat.numel()] = flat
    groups = padded.reshape(-1, GROUP_SIZE)
    scales = groups.abs().amax(dim=1) / 7.0
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    quantized = torch.round(groups / scales[:, None]).clamp(-7, 7).to(torch.int8)
    decoded = quantized.float() * scales[:, None]
    decoded = decoded.reshape(-1)[:flat.numel()]
    codes = (quantized.reshape(-1).to(torch.int16) + 8).to(torch.uint8)
    if codes.numel() % 2:
        codes = torch.cat((codes, torch.zeros(1, dtype=torch.uint8)))
    packed_bytes = codes[0::2] | (codes[1::2] << 4)
    stored_bytes = packed_bytes.numel() + scales.to(torch.float16).numel() * 2
    return decoded.reshape(values.shape), stored_bytes

