from __future__ import annotations
import json, math, struct, time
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
TILE_SIZES = (128, 256, 512, 1024)
MODEL_K = (0, 1, 2, 4, 8, 12)

def rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm((a-b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-30))

def shuffle_fp16(a):
    raw = np.ascontiguousarray(a, dtype=np.float16).view(np.uint8).reshape(-1, 2)
    return raw[:, 1].tobytes() + raw[:, 0].tobytes()

def unshuffle_fp16(data, count):
    b = np.frombuffer(data, dtype=np.uint8)
    if b.size != count * 2:
        raise ValueError("wrong shuffled residual byte count")
    out = np.empty((count, 2), dtype=np.uint8)
    out[:, 1], out[:, 0] = b[:count], b[count:]
    return out.view(np.float16).reshape(-1)

def safetensors_blob(name, shape, metadata, payload):
    header = {
        "__metadata__": {"format": "pt", "morph_spec": json.dumps(metadata, separators=(",", ":"), sort_keys=True)},
        name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, len(payload)]},
    }
    h = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    return struct.pack("<Q", len(h)) + h + payload

def zstd_bytes(data):
    return zstd.ZstdCompressor(level=LEVEL, write_checksum=True, write_content_size=True).compress(data)

def features(h, w):
    r = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    c = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    rr = np.broadcast_to(r, (h, w))
    cc = np.broadcast_to(c, (h, w))
    cols = [np.ones((h,w)), rr, cc, rr*rr, cc*cc, rr*cc]
    for k in range(1, 5):
        cols.extend((np.sin(np.pi*k*rr), np.cos(np.pi*k*rr),
                     np.sin(np.pi*k*cc), np.cos(np.pi*k*cc)))
    for kr in (1, 2):
        for kc in (1, 2):
            cols.append(np.sin(np.pi*kr*rr) * np.sin(np.pi*kc*cc))
            cols.append(np.cos(np.pi*kr*rr) * np.cos(np.pi*kc*cc))
    return np.stack([x.reshape(-1) for x in cols], axis=1)

def discover_models(tile):
    """Greedy orthogonal matching pursuit over a deterministic 2-D equation basis."""
    y = tile.astype(np.float64).reshape(-1)
    f = features(*tile.shape)
    norms = np.linalg.norm(f, axis=0)
    f = f / np.maximum(norms, 1e-30)
    selected, models = [], {0: ([], [])}
    residual = y.copy()
    wanted = sorted(set(MODEL_K) - {0})
    max_k = max(wanted)
    for k in range(1, max_k + 1):
        corr = f.T @ residual
        if selected:
            corr[np.asarray(selected)] = 0.0
        pick = int(np.argmax(np.abs(corr)))
        selected.append(pick)
        coef_norm, *_ = np.linalg.lstsq(f[:, selected], y, rcond=None)
        residual = y - f[:, selected] @ coef_norm
        if k in wanted:
            # Convert normalized-basis coefficients back to the canonical basis.
            models[k] = (selected.copy(), (coef_norm / norms[selected]).tolist())
    return models

def tolerance_for(diff, weight_norm):
    """Largest representable threshold satisfying the global squared-error budget."""
    flat = np.asarray(diff, dtype=np.float32).ravel()
    order = np.argsort(flat, kind="quicksort")
    vals = flat[order].astype(np.float64)
    cumulative = np.cumsum(vals * vals, dtype=np.float64)
    budget = (ERROR_LIMIT * max(weight_norm, 1e-30)) ** 2
    pos = int(np.searchsorted(cumulative, budget, side="right")) - 1
    if pos < 0:
        return 0.0
    return float(vals[pos])

def equation_from_model(tile_shape, model):
    indices, coeff = model
    if not indices:
        return np.zeros(tile_shape, dtype=np.float32)
    f = features(*tile_shape)
    # Basis columns are deterministic; coefficients are stored in basis units.
    return (f[:, indices] @ np.asarray(coeff, dtype=np.float64)).reshape(tile_shape).astype(np.float32)

def main():
    started = time.time()
    path = hf_hub_download(repo_id=REPO, filename=SHARD, repo_type="model")
    with safe_open(path, framework="np") as f:
        source = f.get_tensor(KEY)
    source_dtype = str(source.dtype)
    w = np.ascontiguousarray(source.astype(np.float16, copy=False))
    wf = w.astype(np.float32)
    rows, cols = w.shape
    count = w.size
    norm_w = float(np.linalg.norm(w.astype(np.float64).ravel()))
    print(json.dumps({"stage":"loaded","tensor":KEY,"shape":[rows,cols],"source_dtype":source_dtype,
                      "reference_dtype":"float16","values":count}), flush=True)

    native = safetensors_blob(KEY, w.shape, {"format":"native-fp16"}, w.tobytes())
    shuffled_native = safetensors_blob(KEY, w.shape, {"format":"native-fp16-byte-shuffled"}, shuffle_fp16(w))
    native_z = zstd_bytes(native)
    shuffled_z = zstd_bytes(shuffled_native)

    results = []
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((32, cols), dtype=np.float32)
    reference_output = x @ wf.T

    for tile_size in TILE_SIZES:
        tile_rows = math.ceil(rows / tile_size)
        tile_cols = math.ceil(cols / tile_size)
        tile_models = []
        for tr in range(tile_rows):
            for tc in range(tile_cols):
                r0, r1 = tr*tile_size, min((tr+1)*tile_size, rows)
                c0, c1 = tc*tile_size, min((tc+1)*tile_size, cols)
                models = discover_models(w[r0:r1, c0:c1])
                tile_models.append((tr, tc, r0, r1, c0, c1, models))
        print(json.dumps({"stage":"equations_discovered","tile_size":tile_size,
                          "tiles":len(tile_models),"basis_terms":26,"model_sizes":list(MODEL_K)}), flush=True)

        for k in MODEL_K:
            equation = np.zeros(w.shape, dtype=np.float32)
            tile_specs = []
            for tr,tc,r0,r1,c0,c1,models in tile_models:
                model = models[k]
                eq = equation_from_model((r1-r0,c1-c0), model)
                equation[r0:r1,c0:c1] = eq
                tile_specs.append({"tile":[tr,tc],"rows":[r0,r1],"cols":[c0,c1],
                                   "terms":[[int(i),float(v)] for i,v in zip(*model)]})
            diff = np.abs(wf - equation)
            tol = tolerance_for(diff, norm_w)
            hit = diff <= tol
            residual = w.copy()
            residual[hit] = np.float16(0.0)
            zero_miss = (~hit) & (w == 0)
            residual[zero_miss] = np.float16(-0.0)
            reconstructed = np.where(hit, equation, wf)
            weight_error = rel_l2(reconstructed, wf)

            metadata = {
                "version":2,"shape":[rows,cols],"dtype":"F16","tile_size":tile_size,
                "tile_grid":[tile_rows,tile_cols],"equation_basis":"poly2d_fourier_v1",
                "basis_terms":26,"model_terms_per_tile":k,"tolerance":tol,
                "mode":"original_weight_misses","tile_equations":tile_specs,
                "error_limit_relative_l2":ERROR_LIMIT
            }
            blob = safetensors_blob(KEY,w.shape,metadata,shuffle_fp16(residual))
            packed = zstd_bytes(blob)

            # Decode from the actual compressed artifact, not in-memory residuals.
            decoded = zstd.ZstdDecompressor().decompress(packed)
            hlen = struct.unpack("<Q",decoded[:8])[0]
            header = json.loads(decoded[8:8+hlen])
            payload = decoded[8+hlen:]
            decoded_residual = unshuffle_fp16(payload,count).reshape(w.shape)
            roundtrip_exact = bool(np.array_equal(decoded_residual.view(np.uint16),residual.view(np.uint16)))
            miss = decoded_residual.view(np.uint16) != 0
            decoded_equation = np.zeros(w.shape,dtype=np.float32)
            # Evaluate the equation from serialized metadata, independently.
            for entry in header["__metadata__"]["morph_spec"],:
                pass
            spec = json.loads(header["__metadata__"]["morph_spec"])
            for entry in spec["tile_equations"]:
                r0,r1=entry["rows"]; c0,c1=entry["cols"]
                model=([int(t[0]) for t in entry["terms"]],[float(t[1]) for t in entry["terms"]])
                decoded_equation[r0:r1,c0:c1]=equation_from_model((r1-r0,c1-c0),model)
            decoded_weight = np.where(miss,decoded_residual.astype(np.float32),decoded_equation)
            decode_error = rel_l2(decoded_weight,wf)

            # Equation-first tile GEMM plus correction only at residual misses.
            output = np.zeros((x.shape[0],rows),dtype=np.float32)
            for entry in spec["tile_equations"]:
                r0,r1=entry["rows"]; c0,c1=entry["cols"]
                model=([int(t[0]) for t in entry["terms"]],[float(t[1]) for t in entry["terms"]])
                eq=equation_from_model((r1-r0,c1-c0),model)
                rest=decoded_residual[r0:r1,c0:c1]
                m=rest.view(np.uint16)!=0
                output[:,r0:r1] += x[:,c0:c1] @ eq.T
                for local in range(r1-r0):
                    nz=np.flatnonzero(m[local])
                    if nz.size:
                        delta=rest[local,nz].astype(np.float32)-eq[local,nz]
                        output[:,r0+local] += x[:,c0+nz] @ delta
            activation_error=rel_l2(output,reference_output)
            item={
                "tile_size":tile_size,"tile_count":len(tile_models),"model_terms_per_tile":k,
                "equation_hit_rate":float(hit.mean()),"tolerance":tol,
                "weight_relative_l2":weight_error,"decode_relative_l2":decode_error,
                "activation_relative_l2":activation_error,"byte_shuffle_bit_exact":roundtrip_exact,
                "nonzero_residuals":int(np.count_nonzero(residual.view(np.uint16))),
                "header_bytes":len(blob)-len(shuffle_fp16(residual))-8,
                "container_bytes":len(blob),"zstd_bytes":len(packed),
                "storage_reduction_vs_native_zstd":1-len(packed)/len(native_z),
                "storage_reduction_vs_shuffled_native_zstd":1-len(packed)/len(shuffled_z),
                "pass":bool(weight_error<=ERROR_LIMIT and decode_error<=ERROR_LIMIT and
                            activation_error<=ERROR_LIMIT and roundtrip_exact and len(packed)<len(shuffled_z))
            }
            results.append(item)
            print(json.dumps({"stage":"candidate_complete",**item}),flush=True)

    valid=[r for r in results if r["pass"]]
    best=min(valid,key=lambda r:r["zstd_bytes"]) if valid else min(results,key=lambda r:r["zstd_bytes"])
    summary={
        "dataset":REPO,"tensor":KEY,"shape":[rows,cols],"values":count,
        "checkpoint_dtype":source_dtype,"reference_dtype":"float16",
        "error_limit_relative_l2":ERROR_LIMIT,"zstd_level":LEVEL,
        "baseline":{"native_safetensors_bytes":len(native),"native_zstd_bytes":len(native_z),
                    "byte_shuffled_native_zstd_bytes":len(shuffled_z)},
        "candidates":results,"best":best,"valid_candidates":len(valid),
        "storage_reduction_vs_native_zstd":best["storage_reduction_vs_native_zstd"],
        "storage_reduction_vs_shuffled_native_zstd":best["storage_reduction_vs_shuffled_native_zstd"],
        "runtime_seconds":time.time()-started,
        "pass":bool(valid),
        "notes":"Data-driven per-tile orthogonal matching pursuit over a 26-term polynomial/Fourier coordinate equation basis. Each tile stores only selected basis indices and fitted coefficients. Residual grid retains original FP16 misses; +0 denotes hits and -0 escapes true zero misses. Acceptance requires full compressed artifact smaller than byte-shuffled FP16+Zstd and weight/decode/activation relative L2 all within the 0.95% limit."
    }
    Path("morph_olmoe_exact_pipeline_results.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({"stage":"complete","summary":summary},indent=2),flush=True)
    if not summary["pass"]:
        raise SystemExit("No candidate passed full storage and accuracy acceptance criteria.")

if __name__=="__main__":
    main()
