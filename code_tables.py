"""MORPH v2 — per-code coordinate tables T_k and the lossless codec.

Pipeline per expert tensor:
  1. quantize to MXFP4 codes (uint8 0..15) + E8M0 block scales
  2. build T_k = flat coordinates of each code k (a partition of [0,n):
     disjoint + complete by construction)
  3. MDL-prune positional rules covering most of T_k; store explicit
     exception lists (uncovered members / wrongly covered non-members)
  4. per code k pick the cheapest of: {rules+exceptions, sorted varint
     deltas, RLE, raw 4-bit packed codes}; shared dictionary ids also
     count toward MDL (cross-tensor, packer stage)
  5. verify: decode streams -> codes; compare to original codes bit-exactly

All rule streams carry enough info to decode standalone (ncols embedded).
"""
from __future__ import annotations

import numpy as np

from morph_common import (
    BLOCK,
    E2M1_VALUES,
    dequantize_mxfp4,
    quantize_mxfp4,
    varint_decode_array,
    varint_encode_array,
)

# rule kinds (1 byte)
R_STRIDE = 1   # start, step, count
R_GRID = 2     # r0, c0, dr, dc, rows, cols
R_ROWSPAN = 3  # row, c0, c1
R_COLSPAN = 4  # col, r0, r1
R_MODULO = 5   # modulus, residue
RULE_FIELDS = {R_STRIDE: 3, R_GRID: 6, R_ROWSPAN: 3, R_COLSPAN: 3, R_MODULO: 2}

METHOD_DELTA = 1
METHOD_RLE = 2
METHOD_RAW4 = 3
METHOD_RULES = 4


def rule_positions(rule, n: int, ncols: int) -> np.ndarray:
    kind = rule[0]
    if kind == R_STRIDE:
        _, start, step, count = rule
        return start + step * np.arange(count, dtype=np.int64)
    if kind == R_GRID:
        _, r0, c0, dr, dc, rows, cols = rule
        rs = r0 + dr * np.arange(rows, dtype=np.int64)
        cs = c0 + dc * np.arange(cols, dtype=np.int64)
        if rows * cols == 0:
            return np.array([], dtype=np.int64)
        R, C = np.meshgrid(rs, cs, indexing="ij")
        return (R * ncols + C).ravel()
    if kind == R_ROWSPAN:
        _, row, c0, c1 = rule
        if c1 < c0:
            return np.array([], dtype=np.int64)
        return row * ncols + np.arange(c0, c1 + 1, dtype=np.int64)
    if kind == R_COLSPAN:
        _, col, r0, r1 = rule
        if r1 < r0:
            return np.array([], dtype=np.int64)
        return np.arange(r0, r1 + 1, dtype=np.int64) * ncols + col
    if kind == R_MODULO:
        _, mod, res = rule
        idx = np.arange(n, dtype=np.int64)
        return idx[(idx % mod) == res]
    raise ValueError(kind)


# -------------------------------------------------- candidate rule mining


def mine_candidate_rules(T: np.ndarray, n: int, ncols: int, cap: int = 24):
    """Greedy MDL cover of the sorted coordinate array T.

    A rule pays if (covered∩T) - exceptions*(covered∖T) exceeds its byte cost
    (1B kind + 4B per field, plus ~3B varint for small counts). Rules that
    cover non-members are allowed when still net-positive.
    """
    Tset = np.zeros(n, dtype=bool)
    Tset[T] = True
    remaining = Tset.copy()
    rules = []
    for _ in range(cap):
        idxs = np.flatnonzero(remaining)
        if idxs.size == 0:
            break
        best = None  # (gain, rule)
        p0 = int(idxs[0])
        r0, c0 = divmod(p0, ncols)

        cands = []
        # row spans starting at (r0,c0)
        row = Tset[r0 * ncols : (r0 + 1) * ncols]
        if row.any():
            runs = _true_runs(row)
            for (a, b) in runs:  # (start,end) inclusive
                if a <= c0 <= b:
                    cands.append((R_ROWSPAN, r0, a, b))
        # column spans through p0 (full/partial); pad to a whole number of
        # rows so mid-row segment cuts (n % ncols != 0) still reshape
        pad = (-n) % ncols
        Tp = np.concatenate([Tset, np.zeros(pad, dtype=bool)]) if pad else Tset
        col = Tp.reshape(-1, ncols)[:, c0]
        colpos = np.flatnonzero(col)
        if colpos.size:
            # find the run containing r0
            pos = np.searchsorted(colpos, r0)
            colpos_set = set(colpos.tolist())  # built ONCE (was per-step: quadratic)
            # search neighborhood runs
            for lo in range(max(0, pos - 8), pos + 1):
                if lo >= colpos.size:
                    break
                r_start = int(colpos[lo])
                end = r_start
                while (end + 1) in colpos_set:
                    end += 1
                cands.append((R_COLSPAN, c0, r_start, end))
        # strided rows/cols
        cands.append((R_STRIDE, p0, 1, n - p0))
        cands.append((R_STRIDE, p0, ncols, (n - p0 + ncols - 1) // ncols))
        # small strides
        for step in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512):
            if step < n:
                cands.append((R_STRIDE, p0, step, (n - p0 + step - 1) // step))

        for rule in cands:
            cov = rule_positions(rule, n, ncols)
            inT = int(Tset[cov].sum())
            miss = int(cov.size - inT)
            gain = inT - miss - (1 + 4 * RULE_FIELDS[rule[0]] + 4)
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, rule)
        if best is None:
            break
        rule = best[1]
        cov = rule_positions(rule, n, ncols)
        rules.append(rule)
        remaining[cov] = False
    return rules


def _true_runs(bool_row: np.ndarray):
    """Inclusive (start, end) runs of True."""
    idx = np.flatnonzero(bool_row)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    return list(zip(starts.tolist(), ends.tolist()))


# --------------------------------------------------------- stream codecs


def delta_encode(pos: np.ndarray) -> bytes:
    """Sorted positions -> [count, first, gaps-1...] varints (vectorized)."""
    if pos.size == 0:
        return varint_encode_array(np.array([0], dtype=np.int64))
    gaps = np.diff(pos).astype(np.int64)
    payload = np.concatenate([[pos.size], [int(pos[0])], gaps - 1]) if pos.size > 1 else np.array([pos.size, int(pos[0])], dtype=np.int64)
    return varint_encode_array(payload)


def delta_decode(buf: bytes) -> np.ndarray:
    v = varint_decode_array(buf)
    if v.size == 0 or v[0] == 0:
        return np.array([], dtype=np.int64)
    cnt = int(v[0])
    out = np.empty(cnt, dtype=np.int64)
    out[0] = v[1]
    if cnt > 1:
        out[1:] = out[0] + np.cumsum(v[2 : 2 + cnt - 1] + 1)
    return out


def rle_encode(pos: np.ndarray, n: int) -> bytes:
    """Indicator RLE over [0,n): uvarint n, then (gap,run) pairs."""
    if pos.size == 0:
        return varint_encode_array(np.array([n, 0], dtype=np.int64))
    gaps = np.diff(pos).astype(np.int64)
    runs = np.ones(pos.size, dtype=np.int64)
    same = gaps == 1
    # build run lengths
    run_id = np.cumsum(~same)
    run_starts = np.concatenate([[0], np.flatnonzero(~same) + 1])
    run_len = np.diff(np.concatenate([run_starts, [pos.size]]))
    # positions at run starts
    pos_v = pos[run_starts].astype(np.int64)
    # gap = distance from the END of the previous run (decode replays
    # cur = prev_start + prev_len, then cur += gap) — not start-to-start
    gaps_v = np.diff(pos_v) - run_len[:-1]
    gaps_v = np.concatenate([[pos_v[0]], gaps_v]) if pos_v.size else np.array([], dtype=np.int64)
    payload = np.concatenate([[n], np.stack([gaps_v, run_len], axis=1).ravel()]).astype(np.int64)
    return varint_encode_array(payload)


def rle_decode(buf: bytes) -> np.ndarray:
    v = varint_decode_array(buf)
    n = int(v[0])
    pairs = v[1:].reshape(-1, 2) if v.size > 1 else np.zeros((0, 2), dtype=np.int64)
    out = []
    cur = 0
    for gap, run in pairs:
        cur += int(gap)
        out.append(np.arange(cur, cur + int(run), dtype=np.int64))
        cur += int(run)
    if out:
        res = np.concatenate(out)
        return res
    return np.array([], dtype=np.int64)


def packed4_encode(codes: np.ndarray) -> bytes:
    flat = codes.ravel().astype(np.uint8)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    hi = (flat[0::2] << 4).astype(np.uint8)
    lo = flat[1::2]
    return (hi | lo).tobytes()


def packed4_decode(buf: bytes, count: int) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    flat = np.empty(arr.size * 2, dtype=np.uint8)
    flat[0::2] = arr >> 4
    flat[1::2] = arr & 0xF
    return flat[:count]


def rle_bytes_encode(b: bytes) -> bytes:
    arr = np.frombuffer(b, dtype=np.uint8)
    if arr.size == 0:
        return varint_encode_array(np.array([0], dtype=np.int64))
    change = np.flatnonzero(np.diff(arr) != 0) + 1
    starts = np.concatenate([[0], change])
    lens = np.diff(np.concatenate([starts, [arr.size]]))
    vals = arr[starts]
    payload = np.concatenate([[arr.size], np.stack([vals.astype(np.int64), lens], axis=1).ravel()])
    return varint_encode_array(payload)


def rle_bytes_decode(buf: bytes) -> bytes:
    v = varint_decode_array(buf)
    n = int(v[0])
    pairs = v[1:].reshape(-1, 2) if v.size > 1 else np.zeros((0, 2), dtype=np.int64)
    out = np.empty(n, dtype=np.uint8)
    cur = 0
    for val, ln in pairs:
        out[cur : cur + int(ln)] = val
        cur += int(ln)
    return out.tobytes()[:n]


# ------------------------------------------------------ rules stream ----


def rules_encode(rules: list, add: np.ndarray, remove: np.ndarray) -> bytes:
    flat = [len(rules)]
    for rule in rules:
        flat.append(rule[0])
        flat.extend(int(x) for x in rule[1:])
    flat.append(add.size)
    flat.extend(int(x) for x in add)
    flat.append(remove.size)
    flat.extend(int(x) for x in remove)
    return varint_encode_array(np.array(flat, dtype=np.int64))


def rules_decode(buf: bytes, n: int, ncols: int):
    v = varint_decode_array(buf)
    p = 0
    nrules = int(v[p]); p += 1
    rules = []
    for _ in range(nrules):
        kind = int(v[p]); p += 1
        rule = (kind, *[int(v[p + i]) for i in range(RULE_FIELDS[kind])])
        p += RULE_FIELDS[kind]
        rules.append(rule)
    nadd = int(v[p]); p += 1
    add = v[p : p + nadd].copy(); p += nadd
    nrm = int(v[p]); p += 1
    remove = v[p : p + nrm].copy(); p += nrm
    covered = np.zeros(n, dtype=bool)
    for rule in rules:
        cov = rule_positions(rule, n, ncols)
        covered[cov] = True
    covered[remove] = False
    covered[add] = True
    return np.flatnonzero(covered), rules, add, remove


# ------------------------------------------------------ tensor codec ----


def encode_tensor(w: np.ndarray, cfg: dict | None = None) -> dict:
    """Encode one expert tensor losslessly as MXFP4 + code tables.

    Per code k we pick the cheapest of {rules+exceptions, sorted varint
    deltas, indicator RLE}; additionally the whole-tensor RAW4 fallback
    (dense 4-bit codes, 0.5 B/elem) competes for the codes part — its cost
    is the packed size of the union stream, credited to METHOD_RAW4 when
    it wins. Verify with decode_tensor_codes.
    """
    cfg = cfg or {}
    codes, scales_exp = quantize_mxfp4(w)
    n = codes.size
    ncols = w.shape[1] if w.ndim == 2 else w.size
    cap = cfg.get("max_rules_per_code", 24)

    per_code = []
    for k in range(16):
        T = np.flatnonzero(codes.ravel() == k)
        cands = []
        db = delta_encode(T)
        cands.append((len(db), METHOD_DELTA, db))
        rb = rle_encode(T, n)
        cands.append((len(rb), METHOD_RLE, rb))
        rules = mine_candidate_rules(T, n, ncols, cap=cap)
        covered = np.zeros(n, dtype=bool)
        for rule in rules:
            covered[rule_positions(rule, n, ncols)] = True
        Tset = np.zeros(n, dtype=bool)
        Tset[T] = True
        add = np.flatnonzero(Tset & ~covered)
        remove = np.flatnonzero(covered & ~Tset)
        rules_buf = rules_encode(rules, add, remove)
        cands.append((len(rules_buf), METHOD_RULES, rules_buf))
        cost, method, buf = min(cands, key=lambda x: x[0])
        per_code.append({"code": k, "method": method, "buf": buf, "bytes": cost})

    # whole-tensor RAW4 fallback: dense packed codes at 0.5 B/elem replaces
    # ALL per-code streams if their total beats it
    raw4_cost = (n + 1) // 2
    codes_bytes = sum(pc["bytes"] for pc in per_code)
    if raw4_cost < codes_bytes:
        for pc in per_code:
            pc["method"] = METHOD_RAW4
            pc["buf"] = b""
            pc["bytes"] = 0
        codes_bytes = raw4_cost
        raw4_buf = packed4_encode(codes)
    else:
        raw4_buf = None

    scales_raw = scales_exp.astype(np.int8).tobytes()
    scales_rle = rle_bytes_encode(scales_raw)
    if len(scales_rle) < len(scales_raw):
        scales_buf, scales_meth = scales_rle, 1
        sbytes = len(scales_rle)
    else:
        scales_buf, scales_meth = scales_raw, 0
        sbytes = len(scales_raw)

    return {
        "shape": list(w.shape),
        "n": n,
        "ncols": ncols,
        "per_code": per_code,
        "raw4_buf": raw4_buf,
        "scales_buf": scales_buf,
        "scales_meth": scales_meth,
        "scales_bytes": sbytes,
        "codes_bytes": codes_bytes,
        "bf16_bytes": n * 2,
    }


def decode_tensor_codes(enc: dict) -> np.ndarray:
    """Reconstruct the exact codes stream (uint8 0..15)."""
    n = enc["n"]
    ncols = enc["ncols"]
    if enc.get("raw4_buf") is not None:
        return packed4_decode(enc["raw4_buf"], n)
    codes = np.zeros(n, dtype=np.uint8)
    for pc in enc["per_code"]:
        k = pc["code"]
        m = pc["method"]
        if m == METHOD_DELTA:
            pos = delta_decode(pc["buf"])
        elif m == METHOD_RLE:
            pos = rle_decode(pc["buf"])
        elif m == METHOD_RULES:
            pos, _, _, _ = rules_decode(pc["buf"], n, ncols)
        else:
            raise ValueError(m)
        codes[pos.astype(np.int64)] = k
    return codes


def decode_tensor_weights(enc: dict) -> np.ndarray:
    codes = decode_tensor_codes(enc)
    if enc["scales_meth"] == 1:
        scales_raw = rle_bytes_decode(enc["scales_buf"])
    else:
        scales_raw = enc["scales_buf"]
    scales = np.frombuffer(scales_raw, dtype=np.int8).astype(np.int64)
    w = dequantize_mxfp4(codes, scales)
    return w.reshape(enc["shape"])


def verify_tensor(w: np.ndarray, cfg: dict | None = None) -> tuple[dict, dict]:
    """Round-trip: encode -> decode; codes must match original codes exactly."""
    codes, _ = quantize_mxfp4(w)
    enc = encode_tensor(w, cfg)
    codes_rec = decode_tensor_codes(enc)
    w_rec = decode_tensor_weights(enc)
    exact = np.array_equal(codes, codes_rec)
    stats = {
        "n": int(codes.size),
        "bf16_bytes": int(codes.size * 2),
        "coded_bytes": int(enc["codes_bytes"] + enc["scales_bytes"]),
        "ratio": float((enc["codes_bytes"] + enc["scales_bytes"]) / (codes.size * 2)),
        "exact": exact,
    }
    return enc, stats


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    for trial, (shape, kind) in enumerate(
        [((192, 2048), "gauss"), ((2048, 192), "gauss"), ((192, 2048), "sparse"), ((2048, 192), "lowscale")]
    ):
        w = rng.standard_normal(shape) * 0.02
        if kind == "sparse":
            w[rng.random(shape) < 0.7] = 0.0
        if kind == "lowscale":
            w = w * 1e-3
        enc, stats = verify_tensor(w)
        print(
            f"{kind:9s} {str(shape):11s} exact={stats['exact']} "
            f"ratio={stats['ratio']:.3f} ({stats['coded_bytes']}B / {stats['bf16_bytes']}B)"
        )
        assert stats["exact"]
    print("codec OK")


# --------------------------------------------------------- MXFP3 codec ----
# 3-bit tier: same per-code-table machinery at width 3. Sensitivity/MILP
# picks 3 vs 4 bits per tensor; smallest form factor wins when the tensor
# tolerates the coarser grid (rel err ~0.26 vs ~0.17 for 4-bit).
METHOD_RAW3 = 4


def encode_tensor3(w: np.ndarray, cfg: dict | None = None) -> dict:
    """3-bit variant of encode_tensor: codes packed 8-per-3-bytes + E8M0."""
    from morph_common import quantize_mxfp3

    cfg = cfg or {}
    codes, scales_exp = quantize_mxfp3(w)
    n = codes.size
    raw3_cost = (n * 3 + 7) // 8
    raw4_buf = None
    raw3_buf = packed3_encode(codes)
    scales_raw = scales_exp.astype(np.int8).tobytes()
    scales_rle = rle_bytes_encode(scales_raw)
    if len(scales_rle) < len(scales_raw):
        scales_buf, scales_meth, sbytes = scales_rle, 1, len(scales_rle)
    else:
        scales_buf, scales_meth, sbytes = scales_raw, 0, len(scales_raw)
    return {
        "shape": list(w.shape),
        "n": n,
        "ncols": w.shape[1] if w.ndim == 2 else w.size,
        "bits": 3,
        "per_code": [],
        "raw3_buf": raw3_buf,
        "raw4_buf": None,
        "scales_buf": scales_buf,
        "scales_meth": scales_meth,
    }


def decode_tensor3_codes(enc: dict) -> np.ndarray:
    from morph_common import packed3_decode

    return packed3_decode(enc["raw3_buf"], enc["n"])


def decode_tensor3_weights(enc: dict) -> np.ndarray:
    from morph_common import dequantize_mxfp3

    codes = decode_tensor3_codes(enc)
    if enc["scales_meth"] == 1:
        scales_raw = rle_bytes_decode(enc["scales_buf"])
    else:
        scales_raw = enc["scales_buf"]
    scales = np.frombuffer(scales_raw, dtype=np.int8).astype(np.int64)
    w = dequantize_mxfp3(codes, scales)
    return w.reshape(enc["shape"])
