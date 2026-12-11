"""The small element-wise pieces of a decode layer, fused by torch.compile (Triton) into a few kernels each.
Same arithmetic as the eager code in pockettitan/fast.py (fp32 internals, bf16 roundings at the same points).
Inside a CUDA graph a fused piece costs ~1.5 us instead of ~10 us per original op group.
Eager by default; env POCKETTITAN_COMPILE=1 compiles them with torch.compile."""
import os
import platform

import torch
import torch.nn.functional as F

BF = torch.bfloat16
# Off by default: no measured speed-up (the quantized expert kernel is 77 % of GPU time, E27) and the
# fused reductions change bf16 rounding (~1 ulp), which breaks the tiny-model equivalence threshold.
COMPILE = os.environ.get("POCKETTITAN_COMPILE") == "1"
if COMPILE:
    import torch._dynamo
    import torch._inductor.config as ic
    torch._dynamo.config.cache_size_limit = 64
    ic.emulate_precision_casts = True  # keep every bf16 rounding of the eager code
    if platform.system() == "Windows":
        ic.use_static_cuda_launcher = False  # its launcher passes 64-bit pointers as C long (32-bit on Windows)


def _c(f):
    return torch.compile(f, dynamic=False) if COMPILE else f


def _rms(x, w, eps: float):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(BF)


def _rope(x, cos, sin):
    xf = x.float()
    h = x.shape[-1] // 2
    return torch.cat([xf[..., :h] * cos - xf[..., h:] * sin, xf[..., h:] * cos + xf[..., :h] * sin], -1).to(BF)


def rope_angles(pos, inv_freq):
    """cos/sin of the rotary angles of position pos (eager: the same libm results as the reference code)."""
    a = pos.float()[:, None] * inv_freq[None]
    return a.cos(), a.sin()


@_c
def norm(x, w, eps: float):
    return _rms(x, w, eps)


@_c
def qk_rope(q, k, qn, kn, cos, sin, eps: float):
    """q [H, hd], k [KV, hd] raw projections -> q/k-normed and rotary-embedded (cos/sin from rope_angles)."""
    return _rope(_rms(q, qn, eps), cos, sin), _rope(_rms(k, kn, eps), cos, sin)


@_c
def attend(q, K, V, pos, ar, scale: float):
    """One query over the first S cached positions (masked beyond pos). q [H, hd], K/V [KV, S, hd]."""
    KV, S, hd = K.shape
    qg = q.float().view(KV, -1, hd)
    att = torch.einsum("kgd,ksd->kgs", qg, K.float()) * scale
    att = att.masked_fill(ar > pos, float("-inf")).softmax(-1)
    return torch.einsum("kgs,ksd->kgd", att, V.float()).to(BF).reshape(-1)


@_c
def post_attn(x, o, ln2, ln2n, eps: float):
    """x + o_proj(attn); its post-attention norm (this layer) and the next layer's (for the router guess)."""
    x = x + o
    return x, _rms(x, ln2, eps), _rms(x, ln2n, eps)


@_c
def route(logits, k: int):
    g = torch.softmax(logits.float(), -1).to(BF)
    sc, inds = torch.topk(g, k)
    sc = (sc.float() / sc.float().sum()).to(BF).float()
    return inds, sc / sc.sum()


@_c
def route_masked(logits, allowed, k: int):
    g = torch.softmax(logits.float(), -1).to(BF).masked_fill(~allowed, 0)
    sc, inds = torch.topk(g, k)
    sc = (sc.float() / sc.float().sum()).to(BF).float()
    return inds, sc / sc.sum()


@_c
def swiglu(gu, inter: int):
    return (F.silu(gu[:, :inter]) * gu[:, inter:]).contiguous()


@_c
def weighted_sum(y, sc):
    return (y * sc.to(BF)[:, None]).float().sum(0)


@_c
def add_residual(x, s):
    return x + s.to(BF)
