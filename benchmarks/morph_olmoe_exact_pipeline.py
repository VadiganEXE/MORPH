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
# Reserve activation-error headroom: weight-space tolerance alone slightly
# underestimates the output error after multiplication by calibration inputs.
WEIGHT_SEARCH_LIMIT = 0.0093
LEVEL = 15
TILE_SIZES = (64, 128, 256, 512, 1024, 2048)
MODEL_K = (0, 1, 2, 4, 8, 16, 32, 64, 128)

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
    """Select data-derived 2-D Fourier components from the tile spectrum."""
    h, w = tile.shape
    spectrum = np.fft.fft2(tile.astype(np.float64)) / float(h * w)
    kr, kc = np.indices((h, w), dtype=np.int32)
    pr, pc = (-kr) % h, (-kc) % w
    flat = kr * w + kc
    partner_flat = pr * w + pc
    unique = flat <= partner_flat
    rr, cc = kr[unique], kc[unique]
    values = spectrum[unique]
    self_conjugate = flat[unique] == partner_flat[unique]
    scores = np.abs(values) * np.where(self_conjugate, 1.0, np.sqrt(2.0))
    order = np.argsort(scores)[::-1][:max(MODEL_K)]
    ranked = []
    for q in order:
        ranked.append([int(rr[q]), int(cc[q]), float(values[q].real),
                       float(values[q].imag), bool(self_conjugate[q])])
    return {k: ranked[:k] for k in MODEL_K}

def tolerance_for(diff, quant_error, weight_norm):
    """Largest threshold satisfying the exact FP16-delta reconstruction error budget."""
    d = np.asarray(diff, dtype=np.float32).ravel().astype(np.float64)
    q = np.asarray(quant_error, dtype=np.float32).ravel().astype(np.float64)
    order = np.argsort(d, kind="quicksort")
    ds, qs = d[order], q[order]
    unique, first = np.unique(ds, return_index=True)
    increments = np.add.reduceat(ds * ds - qs * qs, first)
    total = float(np.dot(q, q)) + np.cumsum(increments, dtype=np.float64)
    budget = (WEIGHT_SEARCH_LIMIT * max(weight_norm, 1e-30)) ** 2
    valid = np.flatnonzero(total <= budget)
    return 0.0 if valid.size == 0 else float(unique[valid[-1]])

def equation_from_model(tile_shape, model):
    h, w = tile_shape
    if not model:
        return np.zeros(tile_shape, dtype=np.float32)
    r = np.arange(h, dtype=np.float64)[:, None]
    c = np.arange(w, dtype=np.float64)[None, :]
    out = np.zeros(tile_shape, dtype=np.float64)
    for kr, kc, real, imag, self_conjugate in model:
        phase = (2.0 * np.pi * kr * r / h) + (2.0 * np.pi * kc * c / w)
        if self_conjugate:
            out += real * np.cos(phase)
        else:
            out += 2.0 * (real * np.cos(phase) - imag * np.sin(phase))
    return out.astype(np.float32)

def synthetic_validation():
    """Stress the same FFT equation + FP16 delta + shuffled-Zstd format on known structure."""
    rng = np.random.default_rng(SEED)
    h, w = 256, 256
    r = np.arange(h, dtype=np.float64)[:, None]
    col = np.arange(w, dtype=np.float64)[None, :]
    clean = np.zeros((h, w), dtype=np.float64)
    components = [(3, 7, .42, .2), (11, 2, .24, 1.1), (17, 19, .16, 2.4),
                  (29, 13, .11, .7), (41, 37, .08, 1.9), (53, 61, .05, 2.8),
                  (71, 23, .035, .4), (89, 97, .025, 1.7),
                  (101, 43, .018, 2.1), (7, 111, .014, .9),
                  (127, 83, .010, 2.6), (37, 131, .008, 1.3)]
    for kr, kc, amp, phase in components:
        clean += amp * np.cos(2*np.pi*kr*r/h + 2*np.pi*kc*col/w + phase)
    reports = []
    for noise_ratio in (0.001, 0.005, 0.01, 0.02, 0.05):
        signal_rms = float(np.sqrt(np.mean(clean**2)))
        sample = (clean + rng.standard_normal((h,w))*signal_rms*noise_ratio).astype(np.float16)
        baseline = len(zstd_bytes(safetensors_blob("W", sample.shape, {"format":"native"}, shuffle_fp16(sample))))
        models = discover_models(sample)
        model = models[16]
        equation = equation_from_model(sample.shape, model)
        diff = np.abs(sample.astype(np.float32)-equation)
        # Preserve source FP16 bytes at misses; equation hits become +0.
        tol = tolerance_for(diff, np.zeros_like(diff), float(np.linalg.norm(sample.astype(np.float64))))
        hit = diff <= tol
        residual = sample.copy()
        residual[hit] = np.float16(0)
        residual[(~hit) & (residual == 0)] = np.float16(-0.0)
        metadata = {"version":2,"shape":[h,w],"equation_basis":"fft2d","terms":model,
                    "tolerance":tol,"residual_mode":"original"}
        packed = zstd_bytes(safetensors_blob("W",sample.shape,metadata,shuffle_fp16(residual)))
        reconstructed = np.where(hit, equation, sample.astype(np.float32))
        error = rel_l2(reconstructed,sample.astype(np.float32))
        reports.append({"noise_rms_fraction":noise_ratio,"terms":len(model),
                        "hit_rate":float(hit.mean()),"relative_l2":error,
                        "baseline_bytes":baseline,"morph_bytes":len(packed),
                        "reduction":1-len(packed)/baseline})
    return reports

def main():
    started = time.time()
    synthetic = synthetic_validation()
    print(json.dumps({"stage":"synthetic_validation","results":synthetic}), flush=True)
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
                          "tiles":len(tile_models),"basis_terms":"all_unique_2d_fourier_bins","model_sizes":list(MODEL_K)}), flush=True)

        for k in MODEL_K:
            equation = np.zeros(w.shape, dtype=np.float32)
            tile_specs = []
            for tr,tc,r0,r1,c0,c1,models in tile_models:
                model = models[k]
                eq = equation_from_model((r1-r0,c1-c0), model)
                equation[r0:r1,c0:c1] = eq
                tile_specs.append({"tile":[tr,tc],"rows":[r0,r1],"cols":[c0,c1],
                                   "terms":model})
            diff = np.abs(wf - equation)
            # Original-value miss storage retains the source FP16 byte distribution.
            tol = tolerance_for(diff, np.zeros_like(diff), norm_w)
            hit = diff <= tol
            residual = w.copy()
            residual[hit] = np.float16(0.0)
            zero_miss = (~hit) & (w == 0)
            residual[zero_miss] = np.float16(-0.0)
            reconstructed = np.where(hit, equation, wf)
            weight_error = rel_l2(reconstructed, wf)

            metadata = {
                "version":2,"shape":[rows,cols],"dtype":"F16","tile_size":tile_size,
                "tile_grid":[tile_rows,tile_cols],"equation_basis":"data_driven_fft2d_v1",
                "basis_terms":"all_unique_2d_fourier_bins","model_terms_per_tile":k,"equation_family":"fft2d","tolerance":tol,
                "mode":"original_fp16_misses","tile_equations":tile_specs,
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
            spec = json.loads(header["__metadata__"]["morph_spec"])
            for entry in spec["tile_equations"]:
                r0,r1=entry["rows"]; c0,c1=entry["cols"]
                model=entry["terms"]
                decoded_equation[r0:r1,c0:c1]=equation_from_model((r1-r0,c1-c0),model)
            # +0 is an equation hit; every other bit pattern (including -0)
            # is an original-value miss and must decode to W_res, not W_eq+W_res.
            decoded_weight = np.where(miss, decoded_residual.astype(np.float32), decoded_equation)
            decode_error = rel_l2(decoded_weight,wf)

            # Equation-first tile GEMM plus correction only at residual misses.
            output = np.zeros((x.shape[0],rows),dtype=np.float32)
            for entry in spec["tile_equations"]:
                r0,r1=entry["rows"]; c0,c1=entry["cols"]
                model=entry["terms"]
                eq=equation_from_model((r1-r0,c1-c0),model)
                rest=decoded_residual[r0:r1,c0:c1]
                m=rest.view(np.uint16)!=0
                output[:,r0:r1] += x[:,c0:c1] @ eq.T
                # Residual stores original W at misses. Add (W_res - W_eq)
                # only at misses, preserving equation-first execution.
                correction = rest.astype(np.float32) - eq
                correction[~m] = 0.0
                output[:,r0:r1] += x[:,c0:c1] @ correction.T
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
        "candidates":results,"best":best,"valid_candidates":len(valid),"synthetic_validation":synthetic,
        "storage_reduction_vs_native_zstd":best["storage_reduction_vs_native_zstd"],
        "storage_reduction_vs_shuffled_native_zstd":best["storage_reduction_vs_shuffled_native_zstd"],
        "runtime_seconds":time.time()-started,
        "pass":bool(valid),
        "notes":"Data-driven per-tile 2-D FFT spectral search over every unique conjugate frequency pair. Residual grid stores original FP16 weights at misses and +0 at equation hits; -0 escapes genuine zero-valued misses. Runtime computes W_eq*x plus (W_res-W_eq)*x at misses. Acceptance requires the full compressed artifact to beat byte-shuffled FP16+Zstd and meet the configured weight/decode/activation error limit."
    }
    Path("morph_olmoe_exact_pipeline_results.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({"stage":"complete","summary":summary},indent=2),flush=True)
    if not summary["pass"]:
        raise SystemExit("No candidate passed full storage and accuracy acceptance criteria.")

if __name__=="__main__":
    main()
