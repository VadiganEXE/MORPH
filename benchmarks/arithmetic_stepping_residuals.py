"""Arithmetic stepping + exact residual benchmark for MORPH.

Runs on one real OLMoE MoE expert tensor (128x128 tile and full tensor)
and one Kimi native MXFP4 expert tile. The Kimi reference is the exact
dequantized native FP4/E8M0 value; residuals are stored as FP32 so they
round-trip exactly to that reference. Equation matches are approximate.
"""
from __future__ import annotations
import json, math, struct, zlib
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
import zstandard as zstd

SEED = 20261216
M = 12
ERROR_BUDGET = 0.01
PRIME_STEPS = np.array([.002,.003,.005,.007,.011,.013,.017,.019,.023,.029,.031,.037], dtype=np.float64)
UNIFORM_STEPS = np.linspace(.004, .048, M, dtype=np.float64)
FP4 = np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], dtype=np.float64)
ZC = zstd.ZstdCompressor(level=19, threads=0)

def rel_l2(a, b):
    return float(np.linalg.norm(a.astype(np.float64)-b.astype(np.float64)) /
                 max(np.linalg.norm(a.astype(np.float64)), 1e-30))

def raw(a):
    return np.ascontiguousarray(a).tobytes()

def pack_bits(values, bits):
    v=np.asarray(values,dtype=np.uint64).ravel()
    positions=np.arange(v.size,dtype=np.uint64)*bits
    byte_index=(positions>>3).astype(np.int64)
    shift=(positions&7).astype(np.uint64)
    out=np.zeros((v.size*bits+7)//8,dtype=np.uint8)
    for j in range((bits+14)//8):
        target=byte_index+j
        valid=target<out.size
        part=((v<<shift)>>(8*j))&255
        np.bitwise_or.at(out,target[valid],part[valid].astype(np.uint8))
    return out.tobytes()

def unpack_bits(data,count,bits):
    src=np.frombuffer(data,dtype=np.uint8)
    positions=np.arange(count,dtype=np.uint64)*bits
    byte_index=(positions>>3).astype(np.int64)
    shift=(positions&7).astype(np.uint64)
    word=np.zeros(count,dtype=np.uint64)
    for j in range((bits+14)//8):
        target=byte_index+j
        valid=target<src.size
        word |= np.where(valid,src[np.minimum(target,src.size-1)].astype(np.uint64),0) << (8*j)
    return ((word>>shift)&((1<<bits)-1)).astype(np.uint32)


def byte_plane_shuffle(data, itemsize):
    """Transpose byte lanes: [item0.b0,b1,...] -> [all b0, all b1,...]."""
    a=np.frombuffer(data,dtype=np.uint8)
    if a.size % itemsize: raise ValueError("byte-plane input is not element aligned")
    return a.reshape(-1,itemsize).T.copy().tobytes()

def byte_plane_unshuffle(data, itemsize):
    a=np.frombuffer(data,dtype=np.uint8)
    if a.size % itemsize: raise ValueError("byte-plane input is not element aligned")
    return a.reshape(itemsize,-1).T.copy().tobytes()

def choose_starts(x, steps, phases=128):
    lo,hi=float(np.min(x)),float(np.max(x))
    sample=x if x.size<=100000 else x[np.linspace(0,x.size-1,100000,dtype=np.int64)]
    starts=[]
    for step in steps:
        # Optimize phase on a deterministic representative sample.
        phase=np.linspace(0,step,phases,endpoint=False)
        best=None
        for p in phase:
            start=lo+p
            k=np.rint((sample-start)/step)
            y=np.clip(start+step*k,lo,hi)
            score=float(np.mean((sample-y)**2))
            if best is None or score<best[0]: best=(score,start)
        starts.append(best[1])
    return np.asarray(starts,dtype=np.float64)

def equation_bank(x, steps):
    starts=choose_starts(x,steps)
    lo,hi=float(np.min(x)),float(np.max(x))
    maxk=np.floor((hi-starts)/steps).astype(np.int64)
    return starts,steps.copy(),maxk,lo,hi

def values_for_bank(starts,steps,maxk,x):
    # [M,N] nearest bounded arithmetic value and corresponding integer k.
    k=np.rint((x[None,:]-starts[:,None])/steps[:,None]).astype(np.int64)
    k=np.clip(k,0,maxk[:,None])
    y=starts[:,None]+steps[:,None]*k
    return y,k

def best_assignment(x, starts, steps, maxk):
    y,k=values_for_bank(starts,steps,maxk,x)
    err=np.abs(y-x[None,:])
    owner=np.argmin(err,axis=0)
    ix=np.arange(x.size)
    return y[owner,ix], owner.astype(np.uint8), k[owner,ix].astype(np.uint32), err[owner,ix]

def coordinate_assignment(x, starts, steps, maxk):
    # Deterministic coordinate schedule: owner = flat_index mod M;
    # k = floor(flat_index/M) mod (max_k+1). No owner/k stream is stored.
    ix=np.arange(x.size,dtype=np.uint64)
    owner=(ix%len(steps)).astype(np.uint8)
    period=maxk[owner]+1
    k=((ix//len(steps))%period).astype(np.uint32)
    y=starts[owner]+steps[owner]*k
    return y,owner,k,np.abs(y-x)

def decode_payload(payload, dtype):
    pos=0
    magic,count,mode_id,_=struct.unpack_from('<4sBBH',payload,pos); pos+=8
    if magic!=b'MAE1': raise ValueError('bad arithmetic payload magic')
    starts=[]; steps=[]; maxk=[]
    for _ in range(count):
        a,b,c=struct.unpack_from('<ddI',payload,pos); pos+=20
        starts.append(a); steps.append(b); maxk.append(c)
    n,nres,coord_bits,owner_bits,kbits,route_len=struct.unpack_from('<IIIIII',payload,pos); pos+=24
    clen,=struct.unpack_from('<I',payload,pos); pos+=4
    coord_blob=payload[pos:pos+clen]; pos+=clen
    vlen,=struct.unpack_from('<I',payload,pos); pos+=4
    value_blob=payload[pos:pos+vlen]; pos+=vlen
    rlen,=struct.unpack_from('<I',payload,pos); pos+=4
    route=payload[pos:pos+rlen]
    if rlen!=route_len or pos+rlen!=len(payload): raise ValueError('payload length mismatch')
    starts=np.asarray(starts,dtype=np.float64); steps=np.asarray(steps,dtype=np.float64); maxk=np.asarray(maxk,dtype=np.int64)
    ix=np.arange(n,dtype=np.uint64)
    if mode_id==3:
        if clen!=0 or rlen!=0 or vlen!=n*np.dtype(dtype).itemsize: raise ValueError('invalid zero_grid payload lengths')
        grid=np.frombuffer(byte_plane_unshuffle(value_blob,np.dtype(dtype).itemsize),dtype=dtype).copy()
        if grid.size!=n: raise ValueError('zero_grid element count mismatch')
        hit_mask=np.isnan(grid)
        if int((~hit_mask).sum())!=nres: raise ValueError('zero_grid residual count mismatch')
        owner=(ix%count).astype(np.int64)
        k=((ix//count)%(maxk[owner]+1)).astype(np.int64)
        pred=(starts[owner]+steps[owner]*k).astype(dtype)
        decoded=grid.copy(); decoded[hit_mask]=pred[hit_mask]
        return decoded
    if mode_id==2:
        residual_idx=np.flatnonzero(unpack_bits(coord_blob,n,1)).astype(np.int64)
        if residual_idx.size!=nres: raise ValueError('residual bitmap count mismatch')
    else:
        residual_idx=unpack_bits(coord_blob,nres,coord_bits).astype(np.int64)
    residual=np.frombuffer(value_blob,dtype=dtype).copy()
    if mode_id not in (0,1,2): raise ValueError('unknown arithmetic payload mode')
    matched_mask=np.ones(n,dtype=bool); matched_mask[residual_idx]=False
    matched_count=int(matched_mask.sum())
    decoded=np.empty(n,dtype=dtype)
    if mode_id in (0,2):
        owner=(ix%count).astype(np.int64)
        k=((ix//count)%(maxk[owner]+1)).astype(np.int64)
        pred=starts[owner]+steps[owner]*k
        decoded[:]=pred.astype(dtype)
    else:
        owner_len=(matched_count*owner_bits+7)//8
        owners=unpack_bits(route[:owner_len],matched_count,owner_bits).astype(np.int64)
        kvals=unpack_bits(route[owner_len:],matched_count,kbits).astype(np.int64)
        pred=starts[owners]+steps[owners]*kvals
        decoded[matched_mask]=pred.astype(dtype)
    decoded[residual_idx]=residual
    return decoded

def make_payload(x, starts, steps, maxk, mode, tolerance, assignment=None):
    n=x.size
    if assignment is not None:
        pred,owner,k,abs_err=assignment
    elif mode=="step_indexed":
        pred,owner,k,abs_err=best_assignment(x,starts,steps,maxk)
    else:
        pred,owner,k,abs_err=coordinate_assignment(x,starts,steps,maxk)
    matched=abs_err<=tolerance
    reconstructed=x.copy()
    reconstructed[matched]=pred[matched]
    residual_idx=np.flatnonzero(~matched).astype(np.uint32)
    residual_vals=x[~matched]
    owner_bits=max(1,math.ceil(math.log2(len(steps))))
    kbits=max(1,int(math.ceil(math.log2(int(max(maxk))+1))))
    bank=bytearray()
    mode_id={'coordinate':0,'step_indexed':1,'bitmap_coordinate':2,'zero_grid':3}[mode]
    bank += struct.pack('<4sBBH',b'MAE1',len(steps),mode_id,0)
    for s,st,mk in zip(starts,steps,maxk): bank += struct.pack('<ddI',float(s),float(st),int(mk))
    coord_bits=max(1,math.ceil(math.log2(max(n,2))))
    if mode=='zero_grid':
        if not np.isfinite(x).all(): raise ValueError('zero_grid requires finite source weights; NaN is reserved as the in-band equation-hit marker')
        grid=x.copy()
        grid[matched]=np.array(np.nan,dtype=x.dtype)
        residual_coord=b''
        residual_blob=byte_plane_shuffle(raw(grid),np.dtype(x.dtype).itemsize)
        route=b''
    else:
        if mode=='bitmap_coordinate':
            presence=np.zeros(n,dtype=np.uint8); presence[residual_idx]=1
            residual_coord=pack_bits(presence,1)
        else: residual_coord=pack_bits(residual_idx,coord_bits)
        residual_blob=raw(residual_vals.astype(x.dtype,copy=False))
        if mode=='step_indexed': route=pack_bits(owner[matched],owner_bits)+pack_bits(k[matched],kbits)
        else: route=b''
    payload=(bytes(bank)+struct.pack("<IIIIII",n,len(residual_idx),coord_bits,owner_bits,kbits,len(route))
             +struct.pack("<I",len(residual_coord))+residual_coord
             +struct.pack("<I",len(residual_blob))+residual_blob
             +struct.pack("<I",len(route))+route)
    # Exact residual + approximate equation decoder round-trip.
    decoded=decode_payload(payload,x.dtype)
    if mode=='zero_grid':
        if not np.array_equal(decoded[~matched].view(np.uint8),x[~matched].view(np.uint8)):
            raise AssertionError('zero_grid residual bitwise round-trip failed')
    elif not np.array_equal(decoded[~matched],x[~matched]):
        raise AssertionError('serialized exact residual round-trip failed')
    error=rel_l2(x,decoded)
    return {
      "mode":mode,"tolerance":float(tolerance),"hit_count":int(matched.sum()),
      "hit_rate":float(matched.mean()),"residual_count":int((~matched).sum()),
      "metadata_bytes":len(bank)+len(payload)-len(bank)-len(residual_coord)-len(residual_blob),
      "residual_coordinate_bytes":len(residual_coord),"residual_value_bytes":len(residual_blob),
      "routing_bytes":len(route),"serialized_bytes":len(payload),
      "zlib_bytes":len(zlib.compress(payload,9)),"zstd_bytes":len(ZC.compress(payload)),
      "relative_l2_error":error,"within_error_budget":bool(error<=ERROR_BUDGET+1e-12),
      "decoder_residual_exact":bool(np.array_equal(decoded[~matched].view(np.uint8),x[~matched].view(np.uint8)) if mode=="zero_grid" else np.array_equal(decoded[~matched],x[~matched])),"serialized_decoder_validated":True,
      "equation_hits":[int(np.sum(matched & (owner==i))) for i in range(len(steps))],
      "equation_hit_rates":[float(np.sum(matched & (owner==i))/max(1,np.sum(owner==i))) for i in range(len(steps))],"equation_hit_rates_percent":[100.0*float(np.sum(matched & (owner==i))/max(1,np.sum(owner==i))) for i in range(len(steps))]
    }

def evaluate(x, dtype_label, dataset, tensor, shape, baseline_label, baseline_raw_bytes, baseline_zlib_bytes, baseline_zstd_bytes):
    x=np.asarray(x).reshape(-1)
    # Use exact 0 tolerance as control, then maximize tolerance under global 1% L2.
    results=[]
    for family,steps in (("prime_coprime",PRIME_STEPS),("uniform",UNIFORM_STEPS)):
        starts,steps,maxk,lo,hi=equation_bank(x,steps)
        for mode in ("coordinate","step_indexed","bitmap_coordinate","zero_grid"):
            assignment=(coordinate_assignment(x,starts,steps,maxk) if mode in ("coordinate","bitmap_coordinate","zero_grid")
                        else best_assignment(x,starts,steps,maxk))
            exact=make_payload(x,starts,steps,maxk,mode,0.0,assignment)
            results.append({"family":family,**exact})
            # Monotone search for largest tolerance still satisfying global L2 budget.
            low,high=0.0,float(np.max(np.abs(x)))*2+1e-12
            best=None
            for _ in range(28):
                mid=(low+high)/2
                trial=make_payload(x,starts,steps,maxk,mode,mid,assignment)
                if trial["within_error_budget"]:
                    best=trial; low=mid
                else: high=mid
            if best is None:
                best=make_payload(x,starts,steps,maxk,mode,0.0,assignment)
            results.append({"family":family,**best})
    for row in results:
        row["ratio_vs_raw"] = float(baseline_raw_bytes / max(1,row["serialized_bytes"]))
        row["ratio_vs_zlib"] = float(baseline_zlib_bytes / max(1,row["zlib_bytes"]))
        row["ratio_vs_zstd"] = float(baseline_zstd_bytes / max(1,row["zstd_bytes"]))
    return {"dataset":dataset,"tensor":tensor,"shape":list(shape),"source_dtype":dtype_label,
      "values":int(x.size),"baseline_label":baseline_label,"baseline_raw_bytes":int(baseline_raw_bytes),"baseline_zlib_bytes":int(baseline_zlib_bytes),"baseline_zstd_bytes":int(baseline_zstd_bytes),"results":results}

def load_olmoe():
    repo="allenai/OLMoE-1B-7B-0125"
    shard="model-00001-of-00006.safetensors"
    key="model.layers.0.mlp.experts.0.gate_proj.weight"
    path=hf_hub_download(repo_id=repo,filename=shard,repo_type="model")
    with safe_open(path,framework="pt",device="cpu") as f:
        keys=set(f.keys())
        if key not in keys: raise KeyError(f"{key} missing; available expert keys: {[k for k in keys if 'experts.0' in k][:12]}")
        t=f.get_tensor(key).contiguous()
    if t.dtype not in (torch.float16,torch.bfloat16,torch.float32): raise TypeError(t.dtype)
    # FP16 is the comparison/storage domain for the native unquantized benchmark.
    return t.to(torch.float16).cpu().numpy(),str(t.dtype),key

def load_kimi_tile():
    repo="AlephFunk/Kimi-K3.1-Pro-expert-slices-0-15"
    path=hf_hub_download(repo_id=repo,filename="bundles/expert-00.safetensors",repo_type="model")
    prefix="language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    with safe_open(path,framework="pt",device="cpu") as f:
        keys=set(f.keys())
        if prefix+".weight_packed" not in keys:
            # Bundle-local expert naming fallback.
            prefix="language_model.model.layers.1.block_sparse_moe.experts.0.w1"
        p=f.get_tensor(prefix+".weight_packed")[:128,:64].cpu().numpy().copy()
        s=f.get_tensor(prefix+".weight_scale")[:128,:4].cpu().numpy().copy()
    nibbles=np.stack((p&15,p>>4),axis=-1).reshape(128,128)
    vals=FP4[nibbles.astype(np.int64)]
    scales=np.exp2(s.astype(np.float64)-127.0)
    scales=np.repeat(scales,32,axis=1)
    return (vals*scales).astype(np.float32),{"packed_bytes":int(p.nbytes),"scale_bytes":int(s.nbytes),"native_payload_bytes":int(p.nbytes+s.nbytes),"native_payload":p.tobytes()+s.tobytes()}

def main():
    torch.set_num_threads(2)
    all_results={}
    olmo,dtype,key=load_olmoe()
    baseline_raw=olmo.nbytes
    baseline_z=len(ZC.compress(raw(olmo)))
    # Benchmark both a 128x128 tile and the entire expert projection.
    tile=olmo[:128,:128]
    tile_raw=raw(tile)
    all_results["olmoe_tile"]=evaluate(tile,dtype,"OLMoE-1B-7B-0125",key,(128,128),
       "FP16 128x128 tile",len(tile_raw),len(zlib.compress(tile_raw,9)),len(ZC.compress(tile_raw)))
    all_results["olmoe_full"]=evaluate(olmo,dtype,"OLMoE-1B-7B-0125",key,olmo.shape,
       "FP16 full expert tensor",baseline_raw,len(zlib.compress(raw(olmo),9)),baseline_z)
    kimi,kmeta=load_kimi_tile()
    kbase=raw(kimi.astype(np.float32))
    kbase_z=len(ZC.compress(kbase))
    kimi_native_zlib=len(zlib.compress(kmeta["native_payload"],9))
    kimi_native_zstd=len(ZC.compress(kmeta["native_payload"]))
    all_results["kimi_native_tile"]=evaluate(kimi,"native MXFP4/E8M0 dequantized FP32 exact reference",
      "Kimi K3.1 Pro","layer1.expert0.w1",(128,128),
      f"native MXFP4+E8M0; historical zlib target 7,993",kmeta["native_payload_bytes"],kimi_native_zlib,kimi_native_zstd)
    out={"method":"bounded arithmetic stepping equations + exact residual overrides",
      "equation_count":M,"prime_steps":PRIME_STEPS.tolist(),"uniform_steps":UNIFORM_STEPS.tolist(),
      "relative_l2_error_budget":ERROR_BUDGET,"zero_equation_control":"raw source payload; raw and zstd baselines are recorded per tensor","results":all_results}
    Path("arithmetic_stepping_results.json").write_text(json.dumps(out,indent=2))
    print(json.dumps({"stage":"complete","summary":{k:{"shape":v.get("shape"),"best":min(v.get("results",[]),key=lambda r:r["zstd_bytes"]) if "results" in v else None} for k,v in all_results.items()}},indent=2),flush=True)

if __name__=="__main__": main()
