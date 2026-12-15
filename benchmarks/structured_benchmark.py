"""Reproducible direct-execution benchmark; decomposition time is reported separately."""
import argparse, json, math, time, torch
import torch.nn.functional as F
from morph import decompose_monarch, decompose_butterfly, decompose_kronecker

def timed(fn, device, warmup, repeats):
    for _ in range(warmup): fn()
    if device.type == "cuda": torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(repeats): fn()
    if device.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter()-start)*1000/repeats

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    p.add_argument("--sizes",nargs="+",type=int,default=[16,64,256])
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--repeats",type=int,default=100)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--block-size",type=int,default=0)
    a=p.parse_args(); device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable")
    torch.manual_seed(20261214)
    for n in a.sizes:
        if n < 2 or n&(n-1):
            print(json.dumps({"n":n,"skip":"benchmark requires power-of-two width"})); continue
        block=a.block_size or math.isqrt(n)
        if block*block!=n: raise SystemExit(f"Monarch/Kronecker require n=m^2; n={n} is not square")
        weight=torch.randn(n,n,device=device); x=torch.randn(a.batch,n,device=device)
        dense=lambda:F.linear(x,weight)
        dense_ms=timed(dense,device,10,a.repeats)
        row={"n":n,"batch":a.batch,"device":str(device),"dense_ms":dense_ms}
        factories=[
            ("kron-r4",lambda:decompose_kronecker(weight,(block,block),(block,block),max_relative_error=0.0,max_terms=4)),
            ("monarch",lambda:decompose_monarch(weight,block_size=block)),
            ("butterfly",lambda:decompose_butterfly(weight,steps=a.steps)),
        ]
        for name,factory in factories:
            layer,report=factory(); run=lambda:layer(x)
            latency=timed(run,device,10,a.repeats)
            reference=dense(); output=run()
            error=(output-reference).norm()/reference.norm().clamp_min(1e-30)
            row[name]={"ms":latency,"speedup":dense_ms/latency,"relative_error":float(error),
                       "parameter_ratio":report.original_parameters/report.factor_parameters,
                       "factor_parameters":report.factor_parameters,
                       "decomposition_seconds":getattr(report,"fit_seconds",None)}
        print(json.dumps(row))
if __name__=="__main__": main()
