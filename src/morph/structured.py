"""Direct-execution Monarch and butterfly matrix operators."""
from __future__ import annotations
from dataclasses import dataclass
import math, time, torch
from torch import Tensor, nn

@dataclass(frozen=True)
class StructuredReport:
    method: str
    original_parameters: int
    factor_parameters: int
    relative_frobenius_error: float
    parameter_ratio: float
    fit_steps: int
    fit_seconds: float

def _validate_weight(w: Tensor) -> None:
    if w.ndim != 2 or not w.is_floating_point():
        raise ValueError("weight must be a floating-point 2-D matrix")

class MonarchLinear(nn.Module):
    """M = P L P^T R, with m blocks of size m and n=m^2."""
    def __init__(self, right: Tensor, left: Tensor, bias: Tensor | None = None):
        super().__init__()
        if right.ndim != 3 or left.shape != right.shape or right.shape[-1] != right.shape[-2] or right.shape[0] != right.shape[1]:
            raise ValueError("right and left must both have shape [m,m,m]")
        self.right = nn.Parameter(right.detach().contiguous(), requires_grad=False)
        self.left = nn.Parameter(left.detach().contiguous(), requires_grad=False)
        n = right.shape[0] * right.shape[1]
        if bias is None: self.register_parameter("bias", None)
        else:
            if bias.shape != (n,): raise ValueError("bias must have shape [features]")
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
    @property
    def in_features(self) -> int: return self.right.shape[0] * self.right.shape[1]
    @property
    def out_features(self) -> int: return self.in_features
    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features: raise ValueError(f"expected last dimension {self.in_features}, got {x.shape[-1]}")
        lead=x.shape[:-1]; m=self.right.shape[0]; batch=x.numel()//self.in_features
        z=x.reshape(batch,m,m)
        fr=self.right.unsqueeze(0).expand(batch,-1,-1,-1).reshape(batch*m,m,m)
        z=torch.bmm(z.reshape(batch*m,1,m),fr.transpose(1,2)).reshape(batch,m,m)
        z=z.transpose(1,2).contiguous().reshape(batch,m,m)
        fl=self.left.unsqueeze(0).expand(batch,-1,-1,-1).reshape(batch*m,m,m)
        z=torch.bmm(z.reshape(batch*m,1,m),fl.transpose(1,2)).reshape(batch,m,m)
        z=z.transpose(1,2).contiguous().reshape(*lead,self.in_features)
        return z if self.bias is None else z+self.bias
    def dense_weight(self) -> Tensor:
        eye=torch.eye(self.in_features,device=self.right.device,dtype=self.right.dtype)
        rows=self(eye)
        if self.bias is not None: rows=rows-self.bias
        return rows.T

class ButterflyLinear(nn.Module):
    """log2(n) stages of pairwise 2x2 butterfly mixes; n is a power of two."""
    def __init__(self, factors: Tensor, bias: Tensor | None = None):
        super().__init__()
        if factors.ndim!=4 or factors.shape[-2:]!=(2,2): raise ValueError("factors must have shape [log2(n), n/2, 2, 2]")
        stages,pairs=factors.shape[:2]; n=pairs*2
        if n&(n-1) or stages!=int(math.log2(n)): raise ValueError("factor shape must describe exactly log2(n) stages")
        self.factors=nn.Parameter(factors.detach().contiguous(),requires_grad=False)
        for s in range(stages):
            stride=1<<s; base=torch.arange(n,device=factors.device); i0=base[(base&stride)==0]
            self.register_buffer(f"_idx0_{s}",i0,persistent=False); self.register_buffer(f"_idx1_{s}",i0|stride,persistent=False)
        if bias is None: self.register_parameter("bias",None)
        else:
            if bias.shape!=(n,): raise ValueError("bias must have shape [features]")
            self.bias=nn.Parameter(bias.detach().clone(),requires_grad=False)
    @property
    def in_features(self)->int: return self.factors.shape[1]*2
    @property
    def out_features(self)->int: return self.in_features
    def forward(self,x:Tensor)->Tensor:
        if x.shape[-1]!=self.in_features: raise ValueError(f"expected last dimension {self.in_features}, got {x.shape[-1]}")
        lead=x.shape[:-1]; batch=x.numel()//self.in_features; n=self.in_features
        for stage in range(self.factors.shape[0]):
            stride=1<<stage; groups=n//(2*stride)
            pair=x.reshape(batch,groups,2,stride).permute(0,1,3,2).reshape(batch,n//2,2)
            mixed=torch.einsum("bpi,pji->bpj",pair,self.factors[stage])
            x=mixed.reshape(batch,groups,stride,2).permute(0,1,3,2).reshape(batch,n)
        x=x.reshape(*lead,n)
        return x if self.bias is None else x+self.bias
    def dense_weight(self)->Tensor:
        eye=torch.eye(self.in_features,device=self.factors.device,dtype=self.factors.dtype); rows=self(eye)
        if self.bias is not None: rows=rows-self.bias
        return rows.T

def _fit_butterfly(layer:ButterflyLinear,weight:Tensor,steps:int,lr:float)->tuple[float,float]:
    if steps<1 or lr<=0: raise ValueError("steps and lr must be positive")
    layer.factors.requires_grad_(True); opt=torch.optim.Adam([layer.factors],lr=lr)
    eye=torch.eye(weight.shape[1],device=weight.device,dtype=weight.dtype); started=time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True); pred=layer(eye)
        if layer.bias is not None: pred=pred-layer.bias
        loss=(pred.T-weight).square().mean(); loss.backward(); opt.step()
    layer.factors.requires_grad_(False); elapsed=time.perf_counter()-started
    with torch.no_grad(): err=(layer.dense_weight()-weight).norm()/weight.norm().clamp_min(1e-30)
    return float(err),elapsed

def decompose_monarch(weight:Tensor,*,block_size:int|None=None,steps:int|None=None,lr:float|None=None,bias:Tensor|None=None)->tuple[MonarchLinear,StructuredReport]:
    """Optimal Frobenius projection via independent rank-1 SVDs (Dao et al., 2022)."""
    _validate_weight(weight)
    if weight.shape[0]!=weight.shape[1]: raise ValueError("Monarch projection currently requires a square matrix")
    n=weight.shape[0]; m=math.isqrt(n)
    if m*m!=n: raise ValueError("Monarch projection requires n=m^2")
    if block_size is not None and block_size!=m: raise ValueError(f"block_size must equal sqrt(n)={m}")
    if bias is not None and bias.shape!=(n,): raise ValueError("bias must have shape [out_features]")
    started=time.perf_counter(); work=weight.detach().to(device="cpu",dtype=torch.float64)
    blocks=work.reshape(m,m,m,m).permute(1,2,0,3).reshape(m*m,m,m)
    u,s,vh=torch.linalg.svd(blocks,full_matrices=False); scale=s[:,0].clamp_min(0).sqrt()
    left=(u[:,:,0]*scale[:,None]).reshape(m,m,m).permute(0,2,1).contiguous()
    right=(vh[:,0,:]*scale[:,None]).reshape(m,m,m).permute(1,0,2).contiguous()
    layer=MonarchLinear(right.to(weight),left.to(weight),bias=bias); elapsed=time.perf_counter()-started
    with torch.no_grad():
        err=(layer.dense_weight().to(torch.float64)-weight.to(torch.float64)).norm()/weight.to(torch.float64).norm().clamp_min(1e-30)
    params=right.numel()+left.numel()+(bias.numel() if bias is not None else 0); original=weight.numel()+(bias.numel() if bias is not None else 0)
    return layer,StructuredReport("monarch",original,params,float(err),original/max(params,1),0,elapsed)

def decompose_butterfly(weight:Tensor,*,steps:int=500,lr:float=1e-2,bias:Tensor|None=None)->tuple[ButterflyLinear,StructuredReport]:
    _validate_weight(weight)
    if weight.shape[0]!=weight.shape[1]: raise ValueError("ButterflyLinear currently requires a square matrix")
    n=weight.shape[0]
    if n<2 or n&(n-1): raise ValueError("Butterfly width must be a power of two >=2")
    if bias is not None and bias.shape!=(n,): raise ValueError("bias must have shape [out_features]")
    stages=int(math.log2(n)); factors=torch.eye(2,device=weight.device,dtype=weight.dtype).expand(stages,n//2,2,2).clone()
    layer=ButterflyLinear(factors,bias=bias).to(device=weight.device,dtype=weight.dtype)
    with torch.no_grad(): layer.factors.add_(0.01*torch.randn_like(layer.factors))
    err,elapsed=_fit_butterfly(layer,weight.detach(),steps,lr)
    params=layer.factors.numel()+(bias.numel() if bias is not None else 0); original=weight.numel()+(bias.numel() if bias is not None else 0)
    return layer,StructuredReport("butterfly",original,params,err,original/max(params,1),steps,elapsed)
