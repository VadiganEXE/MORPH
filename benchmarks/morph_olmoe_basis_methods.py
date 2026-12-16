from __future__ import annotations
import json, math, struct, time
from pathlib import Path
import numpy as np
import zstandard as zstd
from huggingface_hub import hf_hub_download
from safetensors import safe_open

REPO = "allenai/OLMoE-1B-7B-0125"
LAYER = 0
EXPERTS = 64
K_VALUES = (4, 8, 16, 32)
SEED = 20261216
ERROR_LIMIT = 0.0095
SEARCH_LIMIT = 0.0093
LEVEL = 15

def rel(a, b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    return float(np.linalg.norm((a-b).ravel())/max(np.linalg.norm(b.ravel()),1e-30))

def shuffled(a):
    q=np.ascontiguousarray(a,dtype=np.float16).view(np.uint8).reshape(-1,2)
    return q[:,1].tobytes()+q[:,0].tobytes()

def pack(tensors, metadata, byte_shuffle=True):
    header={"__metadata__":{"format":"pt","morph_spec":json.dumps(metadata,separators=(",",":"),sort_keys=True)}}
    payload=bytearray()
    for name, arr in tensors.items():
        a=np.ascontiguousarray(arr,dtype=np.float16)
        start=len(payload); payload.extend(shuffled(a) if byte_shuffle else a.tobytes())
        header[name]={"dtype":"F16","shape":list(a.shape),"data_offsets":[start,len(payload)]}
    h=json.dumps(header,separators=(",",":"),sort_keys=True).encode()
    h+=b" "*((8-len(h)%8)%8)
    return struct.pack("<Q",len(h))+h+payload

def compress(tensors, metadata):
    return zstd.ZstdCompressor(level=LEVEL,write_checksum=True,write_content_size=True).compress(pack(tensors,metadata))

def unshuffle(data, count):
    b=np.frombuffer(data,dtype=np.uint8)
    if b.size != count*2: raise ValueError("invalid shuffled FP16 tensor length")
    out=np.empty((count,2),dtype=np.uint8)
    out[:,1]=b[:count]; out[:,0]=b[count:]
    return out.view(np.float16)

def decode_artifact(blob):
    raw=zstd.ZstdDecompressor().decompress(blob)
    hlen=struct.unpack("<Q",raw[:8])[0]
    header=json.loads(raw[8:8+hlen])
    payload=memoryview(raw)[8+hlen:]
    decoded={}
    for name,spec in header.items():
        if name=="__metadata__": continue
        a,b=spec["data_offsets"]
        count=int(np.prod(spec["shape"]))
        decoded[name]=unshuffle(payload[a:b],count).reshape(spec["shape"])
    return decoded

def get_tensor(index, expert):
    key=f"model.layers.{LAYER}.mlp.experts.{expert}.gate_proj.weight"
    shard=index["weight_map"].get(key)
    if shard is None: raise KeyError(f"Missing {key} in safetensors index")
    path=hf_hub_download(REPO,shard,repo_type="model")
    with safe_open(path,framework="np") as f: a=f.get_tensor(key)
    return np.ascontiguousarray(a,dtype=np.float16)

def load_index():
    p=hf_hub_download(REPO,"model.safetensors.index.json",repo_type="model")
    return json.loads(Path(p).read_text())

def baseline_bytes(w):
    return len(compress({"W":w},{"format":"native-fp16-byte-shuffled","shape":list(w.shape)}))

def residual_encode(delta, tol):
    d=np.asarray(delta,dtype=np.float32)
    hit=np.abs(d)<=tol
    r=np.asarray(delta,dtype=np.float16).copy()
    r[hit]=np.float16(0.0)
    # Preserve miss identity for exact source zeros, including negative-zero bit patterns.
    zmiss=(~hit)&(r==0)
    r[zmiss]=np.float16(-0.0)
    return r,hit

def residual_decode(r, eq):
    miss=r.view(np.uint16)!=0
    return np.asarray(eq,dtype=np.float32)+np.where(miss,r.astype(np.float32),0.0)

def choose_tol(delta, reference, limit=SEARCH_LIMIT):
    d=np.asarray(delta,dtype=np.float32)
    ref=np.asarray(reference,dtype=np.float32)
    norm=max(float(np.linalg.norm(ref.astype(np.float64).ravel())),1e-30)
    lo,hi=0.0,float(np.max(np.abs(d)))
    for _ in range(26):
        mid=(lo+hi)*0.5
        err=float(np.linalg.norm(np.where(np.abs(d)<=mid,d,0).astype(np.float64).ravel())/norm)
        if err<=limit: lo=mid
        else: hi=mid
    return lo

def randomized_svd(a,k,seed=SEED):
    # Randomized range finder; no full U/V matrices are materialized.
    a=np.asarray(a,dtype=np.float32)
    m,n=a.shape
    q=min(k+12,min(m,n))
    rng=np.random.default_rng(seed)
    omega=rng.standard_normal((n,q),dtype=np.float32)
    y=a@omega
    for _ in range(2):
        y=a@(a.T@y)
    Q,_=np.linalg.qr(y,mode="reduced")
    b=Q.T@a
    ub,s,vh=np.linalg.svd(b,full_matrices=False)
    left=Q@ub[:,:k]
    singular=s[:k]
    basis=vh[:k,:]
    return left.astype(np.float16),singular.astype(np.float16),basis.astype(np.float16)

def activate(w,x):
    return x@np.asarray(w,dtype=np.float32).T

def method_zero(w,x,base_native,base_shuf):
    t=time.perf_counter()
    wf=w.astype(np.float32)
    tol=choose_tol(wf,wf)
    r,hit=residual_encode(w,tol)
    blob=compress({"residual":r},{"method":"zero-spike","tol":tol,"shape":list(w.shape),"residual_mode":"delta-from-zero","marker":"+0=hit, nonzero/-0=miss"})
    stored=decode_artifact(blob)["residual"]
    decoded=residual_decode(stored,np.zeros_like(wf))
    y0=activate(wf,x); y1=activate(decoded,x)
    return report("M1_zero_spike",blob,wf,decoded,y0,y1,hit,t)

def method_svd(w,x,base_native,base_shuf,k):
    t=time.perf_counter()
    wf=w.astype(np.float32)
    left,singular,basis=randomized_svd(wf,k)
    eq=(left.astype(np.float32)*singular.astype(np.float32)[None,:])@basis.astype(np.float32)
    delta=wf-eq
    tol=choose_tol(delta,wf)
    r,hit=residual_encode(delta,tol)
    blob=compress({"left_vectors":left,"singular_values":singular,"basis":basis,"residual":r},
      {"method":"svd-row-basis","k":k,"tol":tol,"shape":list(w.shape),"equation":"coefficients @ basis","residual_mode":"delta","marker":"+0=hit, nonzero/-0=miss"})
    stored=decode_artifact(blob)
    decoded_eq=(stored["left_vectors"].astype(np.float32)*stored["singular_values"].astype(np.float32)[None,:])@stored["basis"].astype(np.float32)
    decoded=residual_decode(stored["residual"],decoded_eq)
    y0=activate(wf,x); y1=activate(decoded,x)
    return report(f"M2_svd_k{k}",blob,wf,decoded,y0,y1,hit,t,extra={"basis_bytes":left.nbytes+singular.nbytes+basis.nbytes})

def method_cross_expert(index,x,base_native,base_shuf):
    t=time.perf_counter()
    # Accumulate the mean in FP32, one expert at a time to bound peak memory.
    total=None; shape=None
    for e in range(EXPERTS):
        w=get_tensor(index,e).astype(np.float32)
        shape=w.shape
        if total is None: total=np.zeros(shape,dtype=np.float64)
        total+=w
    mean=(total/EXPERTS).astype(np.float16)
    base=mean.astype(np.float32)
    norm_sq=0.0; delta_norm_sq=0.0
    records=[]
    # Tolerance is selected globally across all 64 expert deltas.
    abs_parts=[]
    for e in range(EXPERTS):
        w=get_tensor(index,e)
        d=w.astype(np.float32)-base
        abs_parts.append((e,d,w))
        norm_sq+=float(np.sum(w.astype(np.float64)**2))
        delta_norm_sq+=float(np.sum(d.astype(np.float64)**2))
    # Build fair 64-expert baselines; comparing a 64-expert payload to one expert is invalid.
    expert_weights={f"expert_{e}":w for e,_,w in abs_parts}
    native64=len(zstd.ZstdCompressor(level=LEVEL,write_checksum=True,write_content_size=True).compress(
        pack(expert_weights,{"format":"native-fp16","experts":EXPERTS},byte_shuffle=False)))
    shuffled64=len(zstd.ZstdCompressor(level=LEVEL,write_checksum=True,write_content_size=True).compress(
        pack(expert_weights,{"format":"byte-shuffled-fp16","experts":EXPERTS},byte_shuffle=True)))
    # Find one shared threshold satisfying aggregate relative weight error.
    lo,hi=0.0,max(float(np.max(np.abs(d))) for _,d,_ in abs_parts)
    norm=math.sqrt(norm_sq*EXPERTS) if False else math.sqrt(norm_sq)
    for _ in range(26):
        mid=(lo+hi)*0.5
        err_sq=0.0
        for _,d,_ in abs_parts:
            q=np.where(np.abs(d)<=mid,d,0).astype(np.float64)
            err_sq+=float(np.sum(q*q))
        if math.sqrt(err_sq)/max(norm,1e-30)<=SEARCH_LIMIT: lo=mid
        else: hi=mid
    tol=lo
    tensors={"shared_mean":mean}
    hit_count=0; total_count=0; ref_outputs=[]; dec_outputs=[]
    for e,d,w in abs_parts:
        r,hit=residual_encode(d,tol)
        tensors[f"expert_{e}_residual"]=r
        decoded=residual_decode(r,base)
        ref_outputs.append(activate(w.astype(np.float32),x))
        dec_outputs.append(activate(decoded,x))
        hit_count+=int(hit.sum()); total_count+=hit.size
        records.append({"expert":e,"shape":list(w.shape)})
    meta={"method":"cross-expert-mean-delta","experts":EXPERTS,"tol":tol,
          "shape":list(shape),"base":"shared_mean FP16 once","residual_mode":"W_expert-W_base delta",
          "marker":"+0=hit, nonzero/-0=miss"}
    blob=compress(tensors,meta)
    stored=decode_artifact(blob)
    decoded_base=stored["shared_mean"].astype(np.float32)
    # Reconstruct from the decompressed artifact bytes, not source-side arrays.
    err_sq=0.0; ref_sq=0.0; ref_outputs=[]; dec_outputs=[]
    for e,d,w in abs_parts:
        dec=residual_decode(stored[f"expert_{e}_residual"],decoded_base)
        err_sq+=float(np.sum((dec-w.astype(np.float32)).astype(np.float64)**2))
        ref_sq+=float(np.sum(w.astype(np.float64)**2))
        ref_outputs.append(activate(w.astype(np.float32),x))
        dec_outputs.append(activate(dec,x))
    weight_err=math.sqrt(err_sq/max(ref_sq,1e-30))
    activation_err=rel(np.concatenate(dec_outputs,axis=1),np.concatenate(ref_outputs,axis=1))
    decode_err=weight_err
    elapsed=time.perf_counter()-t
    return {"method":"M3_cross_expert_mean","compressed_bytes":len(blob),
      "improvement_vs_native_zstd_pct":100*(1-len(blob)/native64),
      "improvement_vs_shuffled_zstd_pct":100*(1-len(blob)/shuffled64),
      "weight_relative_error":weight_err,"decode_relative_error":decode_err,
      "activation_relative_error":activation_err,"hit_rate_pct":100*hit_count/max(total_count,1),
      "runtime_seconds":elapsed,"tolerance":tol,"base_bytes":mean.nbytes,"native_64_expert_zstd_bytes":native64,"shuffled_64_expert_zstd_bytes":shuffled64,
      "experts":EXPERTS,"pass":bool(weight_err<=ERROR_LIMIT and activation_err<=ERROR_LIMIT)}

def report(name,blob,reference,decoded,y0,y1,hit,t,extra=None):
    n=len(blob)
    # Baselines are FP16 safetensors payloads with the identical wrapper and compression.
    native=globals()["NATIVE_Z"]; shuffled=globals()["SHUFFLED_Z"]
    return {"method":name,"compressed_bytes":n,
      "improvement_vs_native_zstd_pct":100*(1-n/native),
      "improvement_vs_shuffled_zstd_pct":100*(1-n/shuffled),
      "weight_relative_error":rel(decoded,reference),"decode_relative_error":rel(decoded,reference),
      "activation_relative_error":rel(y1,y0),"hit_rate_pct":100*float(hit.mean()),
      "runtime_seconds":time.perf_counter()-t,"pass":bool(rel(decoded,reference)<=ERROR_LIMIT and rel(y1,y0)<=ERROR_LIMIT),
      **(extra or {})}

def main():
    global NATIVE_Z,SHUFFLED_Z
    start=time.perf_counter()
    idx=load_index()
    w=get_tensor(idx,0)
    x=np.random.default_rng(SEED).standard_normal((32,w.shape[1]),dtype=np.float32)
    # Baselines include standard safetensors header and zstd framing.
    NATIVE_Z=len(zstd.ZstdCompressor(level=LEVEL).compress(pack({"W":w},{"format":"native-fp16"},byte_shuffle=False)))
    SHUFFLED_Z=len(zstd.ZstdCompressor(level=LEVEL).compress(pack({"W":w},{"format":"byte-shuffled-fp16"},byte_shuffle=True)))
    rows=[method_zero(w,x,NATIVE_Z,SHUFFLED_Z)]
    for k in K_VALUES:
        rows.append(method_svd(w,x,NATIVE_Z,SHUFFLED_Z,k))
    # Cross-expert is measured over all 64 experts and includes the shared base.
    rows.append(method_cross_expert(idx,x,NATIVE_Z,SHUFFLED_Z))
    result={"dataset":REPO,"layer":LAYER,"tensor":"gate_proj","expert_count":EXPERTS,
      "shape":list(w.shape),"zstd_level":LEVEL,"error_limit":ERROR_LIMIT,
      "native_zstd_bytes":NATIVE_Z,"shuffled_zstd_bytes":SHUFFLED_Z,
      "methods":rows,"total_runtime_seconds":time.perf_counter()-start}
    Path("morph_olmoe_basis_results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
