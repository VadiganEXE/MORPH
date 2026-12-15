import math
import pytest
import torch
import torch.nn.functional as F
from morph import MonarchLinear, ButterflyLinear, decompose_monarch, decompose_butterfly

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_monarch_direct_matches_dense(dtype):
    torch.manual_seed(1)
    r=torch.randn(4,4,4,dtype=dtype); l=torch.randn_like(r)
    layer=MonarchLinear(r,l); x=torch.randn(3,5,16,dtype=dtype)
    tol=1e-5 if dtype==torch.float32 else 1e-10
    assert torch.allclose(layer(x),F.linear(x,layer.dense_weight()),atol=tol,rtol=tol)

def test_monarch_bias_and_leading_dimensions():
    m=4; eye=torch.eye(m).expand(m,-1,-1).clone(); bias=torch.randn(m*m)
    layer=MonarchLinear(eye,eye,bias); x=torch.randn(2,3,m*m)
    assert torch.allclose(layer(x),F.linear(x,layer.dense_weight(),bias))

def test_butterfly_identity_and_dense_equivalence():
    n=32; factors=torch.eye(2).expand(5,n//2,2,2).clone()
    layer=ButterflyLinear(factors); x=torch.randn(7,n)
    assert torch.allclose(layer(x),x)
    assert torch.allclose(layer(x),F.linear(x,layer.dense_weight()),atol=1e-5,rtol=1e-5)

def test_butterfly_factorized_transform_matches_dense():
    torch.manual_seed(3); n=16; factors=torch.randn(4,n//2,2,2,dtype=torch.float64)
    layer=ButterflyLinear(factors); x=torch.randn(9,n,dtype=torch.float64)
    assert torch.allclose(layer(x),F.linear(x,layer.dense_weight()),atol=1e-10,rtol=1e-10)

@pytest.mark.parametrize("method", ["monarch","butterfly"])
def test_decomposition_runs_and_reports_error(method):
    torch.manual_seed(4); n=16 if method=="monarch" else 8; w=torch.randn(n,n)
    if method=="monarch": layer,report=decompose_monarch(w,block_size=4)
    else: layer,report=decompose_butterfly(w,steps=8,lr=0.02)
    assert layer(torch.randn(3,n)).shape==(3,n)
    assert report.factor_parameters<report.original_parameters
    assert report.relative_frobenius_error>=0
    assert report.fit_steps==(0 if method=="monarch" else 8)

def test_reject_invalid_shapes():
    with pytest.raises(ValueError): decompose_monarch(torch.randn(8,8),block_size=2)
    with pytest.raises(ValueError): decompose_butterfly(torch.randn(12,12),steps=2)
    with pytest.raises(ValueError): MonarchLinear(torch.randn(2,3,3),torch.randn(2,3,3))

@pytest.mark.parametrize("n,block", [(4,2),(9,3),(16,4),(25,5)])
def test_monarch_multiple_widths_and_leading_dimensions(n,block):
    torch.manual_seed(n); right=torch.randn(block,block,block,dtype=torch.float64)
    left=torch.randn_like(right); bias=torch.randn(n,dtype=torch.float64)
    layer=MonarchLinear(right,left,bias); x=torch.randn(2,3,n,dtype=torch.float64)
    assert torch.allclose(layer(x),F.linear(x,layer.dense_weight(),bias),atol=1e-10,rtol=1e-10)

@pytest.mark.parametrize("n", [4,8,16,32,64])
def test_butterfly_multiple_widths_and_leading_dimensions(n):
    torch.manual_seed(n+50); stages=int(math.log2(n))
    layer=ButterflyLinear(torch.randn(stages,n//2,2,2,dtype=torch.float64),torch.randn(n,dtype=torch.float64))
    x=torch.randn(2,3,n,dtype=torch.float64)
    assert torch.allclose(layer(x),F.linear(x,layer.dense_weight(),layer.bias),atol=1e-10,rtol=1e-10)

def test_bias_and_frozen_parameters_after_decomposition():
    torch.manual_seed(71); w=torch.randn(16,16); bias=torch.randn(16)
    layers=[decompose_monarch(w,block_size=4,bias=bias)[0],decompose_butterfly(w,steps=5,bias=bias)[0]]
    for layer in layers:
        assert all(not p.requires_grad for p in layer.parameters())
        x=torch.randn(4,16)
        assert torch.allclose(layer(x),F.linear(x,layer.dense_weight(),bias),atol=1e-5,rtol=1e-5)

def test_monarch_analytical_projection_recovers_exact_structured_matrix():
    torch.manual_seed(92); m=4
    source=MonarchLinear(torch.randn(m,m,m,dtype=torch.float64),torch.randn(m,m,m,dtype=torch.float64))
    target=source.dense_weight(); projected,report=decompose_monarch(target)
    assert report.fit_steps==0 and report.relative_frobenius_error<1e-12
    assert torch.allclose(projected.dense_weight(),target,atol=1e-11,rtol=1e-11)

def test_butterfly_optimizer_recovers_generated_butterfly_matrix():
    torch.manual_seed(93); n=8; stages=int(math.log2(n))
    source=ButterflyLinear(torch.randn(stages,n//2,2,2)); target=source.dense_weight()
    fitted,report=decompose_butterfly(target,steps=1000,lr=1e-2)
    assert report.relative_frobenius_error<5e-3
    assert report.factor_parameters<report.original_parameters
    rel=(fitted.dense_weight()-target).norm()/target.norm()
    assert rel<5e-3
