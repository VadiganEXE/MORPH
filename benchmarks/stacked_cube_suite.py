"""Compare independent 3-D equation blocks with joint fitting of four adjacent blocks.

All source tensors are FP16. The stacked case concatenates four blocks along
the output/X axis, fits one shared coordinate representation, and retains an
FP16 residual. Exact weight reconstruction is verified before timing.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F
from morph.coordinate import decompose_equation_cube

def make_block(shape, seed, mode):
    g = torch.Generator().manual_seed(seed)
    x, y, z = shape
    if mode == "independent":
        w = torch.randn(shape, generator=g)
    elif mode == "shared":
        ax = torch.randn(x, generator=g)
        by = torch.randn(y, generator=g)
        cz = torch.randn(z, generator=g)
        w = ax[:,None,None] * by[None,:,None] * cz[None,None,:]
    elif mode == "smooth":
        a = torch.linspace(-1, 1, x)
        b = torch.linspace(-1, 1, y)
        c = torch.linspace(-1, 1, z)
        w = (1 + .2*a + .1*a*a)[:,None,None] * (1-.3*b+.1*b*b)[None,:,None] * (1+.2*c+.05*c*c)[None,None,:]
        w = w + torch.randn(shape, generator=g) * .01
    else:
        raise ValueError(mode)
    return (w / w.square().mean().sqrt().clamp_min(1e-12) * .02).half().contiguous()

def timed(fn, repeats):
    fn()
    t=time.perf_counter()
    for _ in range(repeats): fn()
    return (time.perf_counter()-t)*1000/repeats

def evaluate(name, w, degree, batch, repeats):
    layer, report = decompose_equation_cube(w, degree_x=degree, degree_y=degree, degree_w=degree)
    pred=layer.dense_cube().detach().half()
    residual=(w.float()-pred.float()).half()
    reconstructed=(pred.float()+residual.float()).half()
    exact=torch.equal(reconstructed,w)
    x=torch.randn(batch,*w.shape[1:],dtype=torch.float16)
    def dense():
        return F.linear(x.flatten(1),w.flatten(1))
    def equation():
        return layer(x)
    def composite():
        return equation()+F.linear(x.flatten(1),residual.flatten(1))
    dense_ms=timed(dense,repeats)
    eq_ms=timed(equation,repeats)
    composite_ms=timed(composite,repeats)
    ref=dense()
    got=composite()
    output_error=float((got.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-30))
    original_bytes=w.numel()*w.element_size()
    repr_bytes=report.representation_parameters*w.element_size()
    residual_bytes=residual.numel()*residual.element_size()
    if not exact:
        repr_bytes=0
        residual_bytes=original_bytes
    return {
      "name":name,"shape":list(w.shape),"source_dtype":"float16",
      "exact_weight_reconstruction":exact,
      "relative_fit_error_before_residual":report.relative_frobenius_error,
      "representation_bytes":repr_bytes,"residual_bytes":residual_bytes,
      "total_bytes":repr_bytes+residual_bytes,"original_bytes":original_bytes,
      "storage_ratio_original_over_total":original_bytes/max(1,repr_bytes+residual_bytes),
      "dense_ms":dense_ms,"equation_only_ms":eq_ms,"composite_ms":composite_ms,
      "equation_only_speedup":dense_ms/max(eq_ms,1e-12),
      "composite_speedup":dense_ms/max(composite_ms,1e-12),
      "relative_output_error":output_error
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--blocks",type=int,default=12)
    ap.add_argument("--x",type=int,default=2048)
    ap.add_argument("--y",type=int,default=32)
    ap.add_argument("--z",type=int,default=64)
    ap.add_argument("--group",type=int,default=4)
    ap.add_argument("--degree",type=int,default=2)
    ap.add_argument("--batch",type=int,default=1)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--threads",type=int,default=1)
    ap.add_argument("--report",default="morph-stacked-block-results.json")
    a=ap.parse_args()
    if min(a.blocks,a.x,a.y,a.z,a.group,a.degree+1,a.batch,a.repeats,a.threads)<1 or a.blocks%a.group:
        raise SystemExit("positive dimensions required and blocks must be divisible by group")
    torch.set_num_threads(a.threads)
    modes=("independent","shared","smooth")
    results=[]
    for mode in modes:
        blocks=[make_block((a.x,a.y,a.z),20261215+i,mode) for i in range(a.blocks)]
        # Compare fitting each block independently against one fit per adjacent group.
        independent=[evaluate(f"{mode}_independent_{i}",w,a.degree,a.batch,a.repeats) for i,w in enumerate(blocks)]
        joint=[]
        for start in range(0,a.blocks,a.group):
            stacked=torch.cat(blocks[start:start+a.group],dim=0).contiguous()
            joint.append(evaluate(f"{mode}_joint_{start//a.group}",stacked,a.degree,a.batch,a.repeats))
        results.append({"distribution":mode,"independent":independent,"joint":joint})
        print(json.dumps({"event":"mode_complete","distribution":mode,
          "independent_exact":sum(r["exact_weight_reconstruction"] for r in independent),
          "joint_exact":sum(r["exact_weight_reconstruction"] for r in joint)}),flush=True)
        del blocks
    summary={"experiment":"FP16 adjacent-block independent-vs-joint 3D equation fit",
      "blocks":a.blocks,"block_shape":[a.x,a.y,a.z],"group_size":a.group,
      "source_bytes":a.blocks*a.x*a.y*a.z*2,"degree":a.degree,"batch":a.batch,
      "repeats":a.repeats,"threads":a.threads,"results":results}
    Path(a.report).write_text(json.dumps(summary,indent=2)+"\\n")
    print(json.dumps({"event":"summary","report":a.report,"source_bytes":summary["source_bytes"]}),flush=True)
if __name__=="__main__": main()
