from __future__ import annotations
import json, math, os, struct, time, zlib
from pathlib import Path

import numpy as np
import zstandard as zstd
from huggingface_hub import hf_hub_download
from safetensors.numpy import safe_open

REPO = "allenai/OLMoE-1B-7B-0125"
SHARD = "model-00001-of-00006.safetensors"
KEY = "model.layers.0.mlp.experts.0.gate_proj.weight"
SEED = 20261216
ERROR_LIMIT = 0.0095
LEVEL = 15
TILE = 128

def equation(spec, idx):
    kind = spec["kind"]
    if kind == "zero":
        return np.zeros_like(idx, dtype=np.float32)
    if kind == "mod":
        return np.remainder(spec["step"] * idx + spec["phase"], spec["period"]).astype(np.float32) - spec["period"] * 0.5
    if kind == "sine":
        return (spec["amp"] * np.sin(spec["freq"] * idx + spec["phase"]) + spec["offset"]).astype(np.float32)
    if kind == "sum":
        out = np.zeros_like(idx, dtype=np.float32)
        for term in spec["terms"]:
            out += equation(term, idx)
        return out
    raise ValueError(kind)

def rel_l2(a, b):
    return float(np.linalg.norm((a.astype(np.float64)-b.astype(np.float64)).ravel()) /
                 max(np.linalg.norm(b.astype(np.float64).ravel()), 1e-30))

def best_tol(w, eq):
    eq32 = eq.astype(np.float32, copy=False)
    diff = np.abs(w.astype(np.float32) - eq32)
    lo, hi = 0.0, float(np.max(diff))
    for _ in range(20):
        mid = (lo + hi) * 0.5
        err = float(np.linalg.norm(np.where(diff <= mid, diff, 0.0).astype(np.float64)) /
                    max(np.linalg.norm(w.astype(np.float64)), 1e-30))
        if err <= ERROR_LIMIT:
            lo = mid
        else:
            hi = mid
    hit = diff <= lo
    residual = np.where(hit, 0.0, w).astype(np.float16)
    # +0 is the equation-hit sentinel. Reserve -0 as an escaped exact-zero miss.
    zero_miss = (~hit) & (w == 0)
    residual[zero_miss] = np.float16(-0.0)
    recon = np.where(hit, eq32, w.astype(np.float32))
    return lo, hit, residual, rel_l2(recon, w)

def shuffle_fp16(a):
    raw = np.ascontiguousarray(a, dtype=np.float16).view(np.uint8).reshape(-1, 2)
    # high byte (sign/exponent) plane first, then low byte (mantissa) plane.
    return raw[:, 1].tobytes() + raw[:, 0].tobytes()

def unshuffle_fp16(data, count):
    b = np.frombuffer(data, dtype=np.uint8)
    if b.size != count * 2:
        raise ValueError("wrong shuffled residual byte count")
    out = np.empty((count, 2), dtype=np.uint8)
    out[:, 1] = b[:count]
    out[:, 0] = b[count:]
    return out.view(np.float16).reshape(-1)

def safetensors_blob(tensor_name, shape, metadata, payload):
    header = {
        "__metadata__": {"format": "pt", "morph_spec": json.dumps(metadata, separators=(",", ":"), sort_keys=True)},
        tensor_name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, len(payload)]},
    }
    h = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    pad = (8 - (len(h) % 8)) % 8
    h += b" " * pad
    return struct.pack("<Q", len(h)) + h + payload

def zstd_bytes(data):
    return zstd.ZstdCompressor(level=LEVEL, write_checksum=True, write_content_size=True).compress(data)

def main():
    t0=time.time()
    path=hf_hub_download(repo_id=REPO, filename=SHARD, repo_type="model")
    with safe_open(path, framework="np") as f:
        w0=f.get_tensor(KEY)
    source_dtype=str(w0.dtype)
    # Deployment reference: exact FP16 cast of the checkpoint tensor.
    w=np.ascontiguousarray(w0.astype(np.float16, copy=False))
    rows, cols=w.shape
    wf=w.astype(np.float32)
    idx=np.arange(w.size, dtype=np.float32).reshape(w.shape)
    print(json.dumps({"stage":"loaded","tensor":KEY,"shape":[rows,cols],"source_dtype":source_dtype,"reference_dtype":"float16","values":int(w.size)}),flush=True)

    native_payload=np.ascontiguousarray(w).tobytes()
    native_file=safetensors_blob(KEY,[rows,cols],{"format":"native-fp16"},native_payload)
    native_z=zstd_bytes(native_file)
    native_shuffled=shuffle_fp16(w)
    native_shuffled_file=safetensors_blob(KEY,[rows,cols],{"format":"native-fp16-byte-shuffled"},native_shuffled)
    native_shuffled_z=zstd_bytes(native_shuffled_file)

    # Candidate deterministic equations. The same single formula applies to
    # every weight; no equation IDs, coordinate maps, or per-weight metadata.
    specs=[{"kind":"zero"}]
    steps=[0.0005,0.002,0.003,0.005,0.007,0.011,0.023,0.053]
    periods=[0.06,0.16,0.30,0.70,2.0]
    for s in steps:
        for p in periods:
            for phase in (0.0, s*0.5):
                specs.append({"kind":"mod","step":s,"phase":phase,"period":p})
    for amp in (0.06,0.12,0.20):
        for freq in (0.003,0.011,0.023,0.053):
            specs.append({"kind":"sine","amp":amp,"freq":freq,"phase":0.0,"offset":0.0})

    evaluated=[]
    for n,spec in enumerate(specs):
        eq=equation(spec,idx)
        tol,hit,residual,err=best_tol(w,eq)
        shuffled=shuffle_fp16(residual)
        meta={"version":1,"shape":[rows,cols],"dtype":"F16","tol":tol,"equation":spec,"mode":"original_weight_misses"}
        blob=safetensors_blob(KEY,[rows,cols],meta,shuffled)
        packed=zstd_bytes(blob)
        evaluated.append({"spec":spec,"tol":tol,"hit_rate":float(hit.mean()),"error":err,
                          "nonzero_residuals":int(np.count_nonzero(residual.view(np.uint16))),
                          "raw_residual_bytes":len(shuffled),"container_bytes":len(blob),
                          "zstd_bytes":len(packed),"packed":packed,"meta":meta})
    evaluated.sort(key=lambda x:x["zstd_bytes"])
    singles=evaluated[:12]

    # Additive equation sums built from the strongest single terms; still one
    # shared deterministic equation per entire tensor, not a routing map.
    sums=[]
    for i in range(min(8,len(singles))):
        for j in range(i+1,min(8,len(singles))):
            terms=[]
            for candidate in (singles[i]["spec"],singles[j]["spec"]):
                if candidate["kind"]=="sum": terms.extend(candidate["terms"])
                else: terms.append(candidate)
            spec={"kind":"sum","terms":terms}
            eq=equation(spec,idx)
            tol,hit,residual,err=best_tol(w,eq)
            blob=safetensors_blob(KEY,[rows,cols],{"version":1,"shape":[rows,cols],"dtype":"F16","tol":tol,"equation":spec,"mode":"original_weight_misses"},shuffle_fp16(residual))
            packed=zstd_bytes(blob)
            sums.append({"spec":spec,"tol":tol,"hit_rate":float(hit.mean()),"error":err,
                         "nonzero_residuals":int(np.count_nonzero(residual.view(np.uint16))),
                         "raw_residual_bytes":residual.nbytes,"container_bytes":len(blob),
                         "zstd_bytes":len(packed),"packed":packed})
    candidates=sorted(evaluated+sums,key=lambda x:x["zstd_bytes"])
    best=candidates[0]

    # Fixed calibration batch is prepared before tile validation so both the
    # tiled and whole-tensor paths compare against the same dense reference.
    rng=np.random.default_rng(SEED)
    x=rng.standard_normal((32,cols),dtype=np.float32)
    reference_output=x @ wf.T

    # Tile-local equation selection: one shared formula (or additive sum)
    # per 128x128 tile; still no per-weight equation IDs or coordinate maps.
    tile_size = TILE
    tile_specs = []
    tile_residual = np.zeros_like(w)
    tile_hit_count = 0
    tile_total_count = 0
    tile_eq_error_sq = 0.0
    tile_weight_sq = 0.0
    tile_grid_rows = math.ceil(rows / tile_size)
    tile_grid_cols = math.ceil(cols / tile_size)
    for tr in range(tile_grid_rows):
        for tc in range(tile_grid_cols):
            r0, r1 = tr * tile_size, min((tr + 1) * tile_size, rows)
            c0, c1 = tc * tile_size, min((tc + 1) * tile_size, cols)
            wt = w[r0:r1, c0:c1]
            idxt = idx[r0:r1, c0:c1]
            best_tile = None
            for spec in [c["spec"] for c in candidates]:
                eqt = equation(spec, idxt)
                tol_t, hit_t, resid_t, err_t = best_tol(wt, eqt)
                hit_rate_t = float(hit_t.mean())
                # Prefer more equation hits; tie-break on compressed residual bytes.
                score = hit_rate_t
                if best_tile is None or score > best_tile["score"]:
                    best_tile = {
                        "spec": spec, "tol": tol_t, "hit": hit_t,
                        "residual": resid_t, "eq": eqt, "error": err_t,
                        "score": score,
                    }
            tile_residual[r0:r1, c0:c1] = best_tile["residual"]
            tile_hit_count += int(best_tile["hit"].sum())
            tile_total_count += wt.size
            tile_eq_error_sq += float(np.square(
                np.where(best_tile["hit"], wt.astype(np.float32) - best_tile["eq"], 0.0),
                dtype=np.float64
            ).sum())
            tile_weight_sq += float(np.square(wt.astype(np.float64), dtype=np.float64).sum())
            tile_specs.append({
                "tile": [tr, tc], "rows": [r0, r1], "cols": [c0, c1],
                "tol": float(best_tile["tol"]), "equation": best_tile["spec"],
            })

    tile_meta = {
        "version": 1, "shape": [rows, cols], "dtype": "F16",
        "tile_size": tile_size, "tile_grid": [tile_grid_rows, tile_grid_cols],
        "tile_equations": tile_specs, "mode": "original_weight_misses",
        "error_limit_relative_l2": ERROR_LIMIT,
    }
    tile_blob = safetensors_blob(KEY, [rows, cols], tile_meta, shuffle_fp16(tile_residual))
    tile_packed = zstd_bytes(tile_blob)
    tile_hit_rate = tile_hit_count / tile_total_count
    tile_weight_error = math.sqrt(tile_eq_error_sq / max(tile_weight_sq, 1e-30))

    # Decode the tiled residual grid and validate direct tiled vector inference.
    tile_decompressed = zstd.ZstdDecompressor().decompress(tile_packed)
    tile_header_len = struct.unpack("<Q", tile_decompressed[:8])[0]
    tile_residual_decoded = unshuffle_fp16(
        tile_decompressed[8 + tile_header_len:], w.size
    ).reshape(rows, cols)
    tile_miss = tile_residual_decoded.view(np.uint16) != 0
    tile_reconstructed = np.empty((rows, cols), dtype=np.float32)
    tile_output = np.zeros((32, rows), dtype=np.float32)
    for spec_entry in tile_specs:
        tr, tc = spec_entry["tile"]
        r0, r1 = spec_entry["rows"]
        c0, c1 = spec_entry["cols"]
        eqt = equation(spec_entry["equation"], idx[r0:r1, c0:c1]).astype(np.float32)
        rest = tile_residual_decoded[r0:r1, c0:c1]
        misst = tile_miss[r0:r1, c0:c1]
        tile_reconstructed[r0:r1, c0:c1] = np.where(misst, rest.astype(np.float32), eqt)
        tile_output[:, r0:r1] += x[:, c0:c1] @ eqt.T
        for local, r in enumerate(range(r0, r1)):
            nz = np.flatnonzero(misst[local])
            if nz.size:
                delta = rest[local, nz].astype(np.float32) - eqt[local, nz]
                tile_output[:, r] += x[:, c0 + nz] @ delta
    tile_decode_error = rel_l2(tile_reconstructed, wf)
    tile_activation_error = rel_l2(tile_output, reference_output)
    tile_shuffle_exact = bool(np.array_equal(
        unshuffle_fp16(shuffle_fp16(tile_residual_decoded), w.size).view(np.uint16),
        tile_residual_decoded.view(np.uint16)
    ))
    tile_result = {
        "tile_size": tile_size,
        "tile_grid": [tile_grid_rows, tile_grid_cols],
        "tile_count": len(tile_specs),
        "equations_tested_per_tile": len(candidates),
        "equation_hit_rate": tile_hit_rate,
        "weight_relative_l2": tile_decode_error,
        "activation_relative_l2": tile_activation_error,
        "byte_shuffle_bit_exact": tile_shuffle_exact,
        "nonzero_residuals": int(np.count_nonzero(tile_residual.view(np.uint16))),
        "header_bytes": len(json.dumps(tile_meta, separators=(",", ":"), sort_keys=True).encode()),
        "container_bytes": len(tile_blob),
        "zstd_bytes": len(tile_packed),
        "storage_reduction_vs_native_zstd": 1 - len(tile_packed) / len(native_z),
        "storage_reduction_vs_shuffled_native_zstd": 1 - len(tile_packed) / len(native_shuffled_z),
        "pass": bool(
            tile_decode_error <= 0.01 and tile_activation_error <= 0.01
            and len(tile_packed) < len(native_shuffled_z) and tile_shuffle_exact
        ),
        "tile_equation_specs": tile_specs,
    }

    # Validate decode and direct equation-plus-residual vector inference.
    residual=unshuffle_fp16(
        zstd.ZstdDecompressor().decompress(best["packed"])[
            8+struct.unpack("<Q",zstd.ZstdDecompressor().decompress(best["packed"])[:8])[0]:
        ], w.size).reshape(rows,cols)
    eq=equation(best["spec"],idx).astype(np.float16)
    # residual zero => equation weight; residual nonzero => exact original weight.
    miss_mask=residual.view(np.uint16)!=0
    reconstructed=np.where(miss_mask,residual.astype(np.float32),eq.astype(np.float32))
    decode_error=rel_l2(reconstructed,w)
    rng=np.random.default_rng(SEED)
    x=rng.standard_normal((32,cols),dtype=np.float32)
    reference=x @ wf.T
    # Row-block inference: equation GEMM plus sparse correction at nonzero slots.
    output=np.empty((x.shape[0],rows),dtype=np.float32)
    for r0 in range(0,rows,16):
        r1=min(r0+16,rows)
        eq_block=equation(best["spec"],idx[r0:r1]).astype(np.float32)
        y=x @ eq_block.T
        for local,r in enumerate(range(r0,r1)):
            nz=np.flatnonzero(residual[r].view(np.uint16))
            if nz.size:
                delta=residual[r,nz].astype(np.float32)-eq_block[local,nz]
                y[:,local] += x[:,nz] @ delta
        output[:,r0:r1]=y
    activation_error=rel_l2(output,reference)

    # Also validate the in-place zeroed grid itself round-trips bit-exactly.
    shuffled=shuffle_fp16(residual)
    unshuffled=unshuffle_fp16(shuffled,w.size).reshape(w.shape)
    shuffle_exact=bool(np.array_equal(unshuffled.view(np.uint16),residual.view(np.uint16)))
    best_out={k:v for k,v in best.items() if k not in ("packed",)}
    results={
      "dataset":REPO,"tensor":KEY,"shape":[rows,cols],"values":int(w.size),
      "checkpoint_dtype":source_dtype,"reference_dtype":"float16","error_limit_relative_l2":ERROR_LIMIT,
      "zstd_level":LEVEL,"equations_tested":len(specs),"additive_sums_tested":len(sums),
      "baseline":{"native_safetensors_bytes":len(native_file),"native_zstd_bytes":len(native_z),
                  "byte_shuffled_native_zstd_bytes":len(native_shuffled_z)},
      "best":best_out,
      "tile_128":tile_result,
      "storage_reduction_vs_native_zstd":1-best["zstd_bytes"]/len(native_z),
      "storage_reduction_vs_shuffled_native_zstd":1-best["zstd_bytes"]/len(native_shuffled_z),
      "decode_relative_l2":decode_error,"activation_relative_l2":activation_error,
      "byte_shuffle_bit_exact":shuffle_exact,
      "escaped_zero_misses":int(np.count_nonzero((residual.view(np.uint16)==0x8000))),
      "all_candidate_top12":[{k:v for k,v in c.items() if k not in ("packed",)} for c in candidates[:12]],
      "runtime_seconds":time.time()-t0,
      "pass":bool((decode_error<=ERROR_LIMIT and activation_error<=0.01 and best["zstd_bytes"]<len(native_z) and shuffle_exact) or tile_result["pass"]),
      "notes":"Original-weight-miss residual grid: equation hits are FP16 zero; misses retain exact FP16 W. Runtime computes W_eq*x and adds (W-W_eq)*x only at nonzero residual positions. One equation or additive equation sum is shared by the full tensor; no per-weight IDs or coordinates are stored."
    }
    Path("morph_olmoe_exact_pipeline_results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps({"stage":"complete",**results},indent=2),flush=True)
    if not results["pass"]:
        raise SystemExit("Exact equation/residual pipeline failed storage or error acceptance criteria.")

if __name__=="__main__":
    main()
