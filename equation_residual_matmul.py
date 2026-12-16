"""MORPH zero-grid equation compression.

One deterministic equation (or additive sum) per tile. W_res has the original
FP16 shape: +0 means equation hit; misses retain original FP16 values. Negative
zero marks a genuine zero-valued miss, avoiding a coordinate map.
Requires PyTorch and either python-zstandard or the zstd CLI.
"""
from __future__ import annotations
import json, math, struct, subprocess
from pathlib import Path
from typing import Any, Iterable
import torch
from torch import Tensor

def equation_grid(shape: tuple[int, int], spec: dict[str, Any], device="cpu", row_start: int = 0) -> Tensor:
    rows_n, cols_n = shape
    r = (torch.arange(rows_n, device=device, dtype=torch.float32) + row_start)[:, None]
    c = torch.arange(cols_n, device=device, dtype=torch.float32)[None, :]
    idx = r * cols_n + c
    out = torch.zeros((rows_n, cols_n), device=device, dtype=torch.float32)
    terms = spec.get("terms")
    if not isinstance(terms, list) or not terms:
        raise ValueError("equation spec requires a non-empty terms list")
    for t in terms:
        kind = t["kind"]
        if kind == "zero":
            continue
        if kind == "bounded_linear_mod":
            period = float(t["period"])
            if period <= 0: raise ValueError("period must be positive")
            out += torch.remainder(float(t["a"]) * idx + float(t.get("phase", 0)), period) - period / 2 + float(t.get("offset", 0))
        elif kind == "sine":
            out += float(t["amplitude"]) * torch.sin(float(t["frequency"]) * idx + float(t.get("phase", 0))) + float(t.get("offset", 0))
        elif kind == "affine":
            out += float(t.get("bias", 0)) + float(t.get("row", 0)) * r + float(t.get("col", 0)) * c
        else:
            raise ValueError(f"unsupported equation term: {kind}")
    return out

def score_equation(weight: Tensor, spec: dict[str, Any], tol: float) -> dict[str, float]:
    w = weight.detach().to(torch.float32)
    eq = equation_grid(tuple(w.shape), spec, w.device)
    hit = (w - eq).abs() <= tol
    denom = torch.linalg.vector_norm(w).clamp_min(torch.finfo(torch.float32).tiny)
    err = torch.where(hit, eq - w, torch.zeros_like(w))
    return {"hit_fraction": float(hit.float().mean()),
            "relative_l2": float(torch.linalg.vector_norm(err) / denom),
            "max_abs_error": float(err.abs().max())}

def choose_equation(weight: Tensor, candidates: Iterable[dict[str, Any]], tol: float,
                    max_relative_l2: float = 0.01) -> tuple[dict[str, Any], dict[str, float]]:
    best = None
    best_metrics = None
    for spec in candidates:
        metrics = score_equation(weight, spec, tol)
        if metrics["relative_l2"] <= max_relative_l2 and (
            best_metrics is None or metrics["hit_fraction"] > best_metrics["hit_fraction"]
        ):
            best, best_metrics = spec, metrics
    if best is None:
        raise ValueError("no candidate meets the relative-L2 error limit")
    return best, best_metrics

def encode_residual(weight: Tensor, spec: dict[str, Any], tol: float, residual_mode: str = "original"):
    if weight.ndim != 2 or not weight.is_floating_point():
        raise TypeError("weight must be a 2-D floating-point tensor")
    if tol < 0: raise ValueError("tol must be nonnegative")
    if residual_mode not in ("delta", "original"):
        raise ValueError("residual_mode must be 'delta' or 'original'")
    original = weight.detach().to(torch.float16)
    eq = equation_grid(tuple(original.shape), spec, original.device)
    diff = original.float() - eq
    hit = diff.abs() <= tol
    # Original-value mode preserves source FP16 byte distribution for Zstd.
    # Runtime subtracts W_eq at misses; delta mode remains optional for experiments.
    residual = (diff.to(torch.float16) if residual_mode == "delta" else original.clone())
    residual[hit] = 0.0
    zero_miss = (~hit) & (residual == 0)
    residual[zero_miss] = -0.0
    reconstructed = eq + residual.float()
    if residual_mode == "original":
        reconstructed = torch.where(hit, eq, original.float())
    norm = torch.linalg.vector_norm(original.float()).clamp_min(torch.finfo(torch.float32).tiny)
    metadata = {"version": 2, "shape": list(original.shape), "dtype": "F16",
                "tol": float(tol), "equation": spec, "residual_mode": residual_mode,
                "hit_fraction": float(hit.float().mean()),
                "relative_l2": float(torch.linalg.vector_norm(reconstructed-original.float())/norm),
                "zero_miss_count": int(zero_miss.sum())}
    return residual.contiguous(), metadata

def _shuffle(residual: Tensor) -> bytes:
    raw = residual.detach().cpu().contiguous().numpy().astype("<f2", copy=False).view("uint8").reshape(-1, 2)
     # Little-endian FP16: byte 1 is sign/exponent; byte 0 is mantissa.
    return raw[:, 1].tobytes() + raw[:, 0].tobytes()

def _unshuffle(data: bytes, count: int) -> bytes:
    if len(data) != count * 2: raise ValueError("bad shuffled FP16 payload length")
    out = bytearray(count * 2)
    out[1::2], out[0::2] = data[:count], data[count:]
    return bytes(out)

def _safetensors_bytes(residual: Tensor, metadata: dict[str, Any]) -> bytes:
    payload = _shuffle(residual)
    header = {"__metadata__": {"morph_spec": json.dumps(metadata, separators=(",", ":"), sort_keys=True)},
              "W_res": {"dtype": "F16", "shape": list(residual.shape), "data_offsets": [0, len(payload)]}}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    return struct.pack("<Q", len(h)) + h + payload

def _compress(data: bytes, level: int) -> bytes:
    try:
        import zstandard as zstd
        return zstd.ZstdCompressor(level=level).compress(data)
    except ImportError:
        return subprocess.run(["zstd", f"-{level}", "-q", "-c"], input=data,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout

def _decompress(data: bytes) -> bytes:
    try:
        import zstandard as zstd
        return zstd.ZstdDecompressor().decompress(data)
    except ImportError:
        return subprocess.run(["zstd", "-d", "-q", "-c"], input=data,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout

def save_morph(path: str | Path, residual: Tensor, metadata: dict[str, Any], level: int = 15) -> int:
    compressed = _compress(_safetensors_bytes(residual, metadata), level)
    Path(path).write_bytes(compressed)
    return len(compressed)

def load_morph(path: str | Path, device="cpu") -> tuple[Tensor, dict[str, Any]]:
    raw = _decompress(Path(path).read_bytes())
    if len(raw) < 8: raise ValueError("truncated safetensors stream")
    n = struct.unpack("<Q", raw[:8])[0]
    end = 8 + n
    header = json.loads(raw[8:end].decode())
    entry = header["W_res"]
    metadata = json.loads(header["__metadata__"]["morph_spec"])
    shape = tuple(entry["shape"])
    start, stop = entry["data_offsets"]
    buf = _unshuffle(raw[end+start:end+stop], math.prod(shape))
    residual = torch.frombuffer(bytearray(buf), dtype=torch.float16).clone().reshape(shape).to(device)
    return residual, metadata

def vector_matmul(x: Tensor, residual: Tensor, metadata: dict[str, Any], row_block: int = 1) -> Tensor:
    """Equation-first matmul with row-local residual correction; no dense W/correction."""
    if x.shape[-1] != residual.shape[1]:
        raise ValueError("input width mismatch")
    if row_block <= 0:
        raise ValueError("row_block must be positive")
    spec = metadata["equation"]
    r = residual.to(x.device)
    flat = x.reshape(-1, residual.shape[1]).float()
    out_features, in_features = r.shape
    result = torch.empty((flat.shape[0], out_features), device=x.device, dtype=torch.float32)
    for first in range(0, out_features, row_block):
        last = min(first + row_block, out_features)
        for row in range(first, last):
            eq = equation_grid((1, in_features), spec, x.device, row_start=row)[0]
            miss = (r[row] != 0) | torch.signbit(r[row])
            nz = torch.nonzero(miss, as_tuple=False).flatten()
            value = flat @ eq
            if nz.numel():
                correction = r[row, nz].float()
                if metadata.get("residual_mode", "original") == "original":
                    correction = correction - eq[nz]
                value = value + flat[:, nz] @ correction
            result[:, row] = value
    return result.reshape(*x.shape[:-1], out_features)

def default_candidates() -> list[dict[str, Any]]:
    candidates = [{"terms": [{"kind": "zero"}]}]
    for a, p, phase in [(0.002,.06,0),(.003,.06,.001),(.005,.16,0),(.007,.16,.002),
                        (.011,.30,0),(.013,.30,.003),(.019,.70,0),(.023,.70,.005),
                        (.053,2.,0),(.127,5.,0)]:
        candidates.append({"terms": [{"kind":"bounded_linear_mod","a":a,"phase":phase,"period":p}]})
    candidates.append({"terms":[{"kind":"sine","amplitude":.12,"frequency":.017}]})
    return candidates
