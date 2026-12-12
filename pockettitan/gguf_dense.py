"""C1: every non-expert tensor of a Qwen4 GGUF (DASLab GSQ-RCO) in the MacEngine, in its stored type, no requantization.

`load_dense(model, gguf_path, check=False)` replaces, in the mlx_qwen4 model, every non-expert weight with the GGUF's:
- Q8_0, Q4_K, Q5_K: repacked exactly into MLX affine quantization, group 32 (QLinear): Q8_0 w = d q, as 8 bits
  (q + 128) with scale d and bias -128 d; K quants w = (d sc) q - dmin m, as 4 / 5 bits with fp32 scale d sc and bias
  -dmin m per 32 weights. Exact (the repacked tensor dequantizes to gguf-py's values; check=True verifies it).
  compact=True (default) keeps the scales as the GGUF stores them (fp16 d, dmin per block, 6-bit sc, m per 32 weights)
  and builds the fp32 scales and biases per call (the same fp32 values: one exact cast, one IEEE product): 8 -> 2
  bytes per 32 weights for Q8_0, 64 -> 20 per 256 for the K quants (-0.21 GB resident), for ~0.03 / ~0.15 ms more per
  call of a Q8_0 / K-quant layer (M2, one token).
- Q6_K (16-weight groups, none in MLX) and IQ4_XS (non-uniform codebook): raw blocks, computed with the Metal kernels of
  pockettitan.gguf_kernels (RawLinear).
- BF16 / F32: as they are. The router and every F32 vector that is exact in bf16 take the MLX dtype (bf16, the same
  values). The folded norms (1 + w: hyper-connection, q / k, indexer, PLE) are NOT exact in bf16 (the MLX checkpoint
  holds their rounding, checked): by default they take the MLX dtype too (the checkpoint's values); f32_norms=True
  keeps them F32, as llama.cpp computes them (mlx_qwen4's RMSNorm returns x's dtype, so the streams stay bf16).
  Measured, WikiText-2 chunks 1-4 cumulative PPL: bf16 3.5670 / 4.7016 / 5.1589 / 5.4211, F32 3.5464 / 4.7266 /
  5.2204 / 5.4784 (llama.cpp 3.6114 / 4.7681 / 5.2470 / 5.4742): mean NLL +0.0105 +- 0.0085, not significant.
- token_embd (BF16, 1 GB): not loaded; its rows are read from the file per call (A7, DiskEmbedding).
The n-gram tables are not load_dense's: the PLE layer reads their rows from disk, from the MLX checkpoint
(mlx_qwen4.NGramReader) or from DASLab's n-gram GGUF (GGUFNGram, below). MTP (blk.40) is not loaded.

Layout differences from the MLX (HF) checkpoint, as llama.cpp's conversion (convert_hf_to_gguf.py, qwen3next):
- attn_qkv_gate = [q; k; v; z] rows, ssm_beta_alpha = [b; a] rows, indexer.{q,k}_proj = the two halves of
  index_qk_proj;
- ssm_a = -exp(A_log);
- the value heads (v rows, z rows, conv channels, a / b / dt / A, ssm_out columns) in another order: GGUF head
  (m % r) n_k + m // r for MLX head m (r = n_v / n_k). Rows are permuted at load; ssm_out's input is gathered per call.

check=True (C1): before any forward, every replaced tensor against the MLX checkpoint's, dequantized: cosine >= 0.98,
norms and the router equal after bf16 rounding, and the repacked / raw form against gguf-py's dequantization.
-> report dict (per-tensor records, resident bytes).
"""
import os
import sys
import re
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from pockettitan import gguf_index, gguf_kernels as gk
from pockettitan.mlx_qwen4 import NGramHash  # one way: mlx_qwen4.load imports this module when it is called

GS = 32


# ---- raw block decoding (numpy), as ggml-quants.c ----

def _f16(b):
    return np.ascontiguousarray(b).view(np.float16)[..., 0]


def _k_scale_min(s):
    """K quants: 12 bytes -> 8 six-bit scales and mins."""
    sc, m = np.empty(s.shape[:-1] + (8,), np.uint8), np.empty(s.shape[:-1] + (8,), np.uint8)
    sc[..., :4], m[..., :4] = s[..., 0:4] & 63, s[..., 4:8] & 63
    sc[..., 4:] = (s[..., 8:12] & 15) | ((s[..., 0:4] >> 6) << 4)
    m[..., 4:] = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)
    return sc, m


def parts_of(kind, raw, rows, cols):
    """Raw blocks [rows, row bytes] -> (q uint8 [rows, cols], bits, d fp16, dmin fp16, sc uint8, m uint8) as stored:
    Q8_0 d [rows, cols/32] (dmin, sc, m None); K quants d, dmin [rows, cols/256], sc, m [rows, cols/256, 8]."""
    if kind == "Q8_0":
        b = raw.reshape(rows, cols // 32, 34)
        # Bias signed bytes by 128 without a temporary int16 matrix.
        q = b[..., 2:] ^ np.uint8(128)
        return q.reshape(rows, cols), 8, _f16(b[..., 0:2]), None, None, None
    nb = cols // 256
    if kind == "Q4_K":
        b = raw.reshape(rows, nb, 144)
        qs = b[..., 16:144].reshape(rows, nb, 4, 32)
        q = np.stack([qs & 15, qs >> 4], axis=3)  # [rows, nb, 4 pairs, lo/hi, 32] = sub-blocks 2j, 2j + 1
        bits = 4
    elif kind == "Q5_K":
        b = raw.reshape(rows, nb, 176)
        qs = b[..., 48:176].reshape(rows, nb, 4, 32)
        qh = b[..., 16:48]  # [rows, nb, 32]: bit u = 5th bit of sub-block u
        hb = (qh[:, :, None, :] >> np.arange(8, dtype=np.uint8)[None, None, :, None]) & 1  # [rows, nb, 8, 32]
        q = np.stack([qs & 15, qs >> 4], axis=3) | (hb.reshape(rows, nb, 4, 2, 32) << 4)
        bits = 5
    else:
        raise ValueError(kind)
    sc, m = _k_scale_min(b[..., 4:16])
    return q.reshape(rows, cols).astype(np.uint8), bits, _f16(b[..., 0:2]), _f16(b[..., 2:4]), sc, m


def affine_of(kind, raw, rows, cols):
    """Raw blocks [rows, row bytes] -> (q uint8 [rows, cols], scale fp32 [rows, cols/32], bias fp32, bits)."""
    q, bits, d, dmin, sc, m = parts_of(kind, raw, rows, cols)
    d = d.astype(np.float32)
    if sc is None:
        return q, d, -128.0 * d, bits
    scale = (d[..., None] * sc.astype(np.float32)).reshape(rows, -1)
    bias = (-(dmin.astype(np.float32)[..., None] * m.astype(np.float32))).reshape(rows, -1)
    return q, scale, bias, bits


def pack(q, bits):
    """uint8 [rows, cols] values < 2**bits -> MLX's little-endian bit stream as uint32 [rows, cols bits / 32].
    The 8-bit result may share storage with q. Treat both as immutable."""
    rows, cols = q.shape
    if bits == 8:
        # The byte stream is already packed. Slices may start at an unaligned address.
        return np.require(np.ascontiguousarray(q).view(np.uint32), requirements=["A"])
    if bits == 4:
        # Adjacent values in MLX order, after the GGUF sub-block permutation.
        pairs = q[:, ::2] | (q[:, 1::2] << 4)
        return np.ascontiguousarray(pairs).view(np.uint32)
    b = ((q[..., None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8).reshape(rows, cols * bits)
    return np.packbits(b, axis=1, bitorder="little").view(np.uint32)


# ---- modules ----

_AFF_REPLACE = os.environ.get("PT_AFFINE_REPLACE") == "1"
_AFF = {"left": int(float(os.environ.get("PT_AFFINE_CACHE_MB", "0")) * 2**20), "used": 0,  # D1 budget, bytes
        "order": os.environ.get("PT_AFFINE_ORDER", "small")}  # small: plan_affine picks the smallest first; first: call order


def _aff_bytes(m):
    """Bytes of a QLinear's fp32 (scales, biases) [rows, cols/32], 0 if they are stored as fp32 already."""
    s = m.scales
    if s.dtype == mx.float32:
        return 0
    return 2 * 4 * s.shape[0] * s.shape[1] * (8 if "sc" in m else 1)


def plan_affine(model, log=None):
    """D1 with a budget: every QLinear is called once per token (per layer), and the cost saved per call is a few small
    graphs, about the same for each: so the smallest linears give the most calls saved per MB. Marks, smallest first,
    the linears whose fp32 scales fit in PT_AFFINE_CACHE_MB (kept at their first call)."""
    if _AFF["left"] <= 0 or _AFF["order"] != "small":
        return 0
    qs = sorted((m for m in model.modules() if isinstance(m, QLinear) and _aff_bytes(m)), key=_aff_bytes)
    left, n = _AFF["left"], 0
    for m in qs:
        nb = _aff_bytes(m)
        if nb > left:
            break
        object.__setattr__(m, "_aff_ok", True)
        left -= nb
        n += 1
    if log:
        log(f"  D1: fp32 scales kept for {n} of {len(qs)} linears ({(_AFF['left'] - left) / 2**20:.0f} MB)")
    return n


class QLinear(nn.Module):
    """y = x W^T, W in MLX affine form (group 32, fp32 scales and biases); output in x's dtype.
    The scales are held either as fp32 `scales`, `biases` [rows, cols/32], or compact, as the GGUF stores them (the
    fp32 values are rebuilt per call, exactly): Q8_0 `scales` = d fp16 (bias = -128 d); K quants `scales` = d,
    `biases` = dmin fp16 [rows, cols/256] and `sc`, `m` uint8 [rows, cols/256, 8] (scale = d sc, bias = -dmin m)."""

    def __init__(self, wq, scales, biases, bits, sc=None, m=None):
        super().__init__()
        self.weight, self.scales, self.bits = wq, scales, bits
        if biases is not None:
            self.biases = biases
        if sc is not None:
            self.sc, self.m = sc, m

    def affine(self):
        """fp32 (scales, biases) [rows, cols/32]. D1: kept after the first call while the PT_AFFINE_CACHE_MB budget lasts
        (the compact form saves memory; rebuilding costs ~480 small graphs per token); off by default until measured."""
        aff = self.__dict__.get("_aff")
        if aff is not None:
            return aff
        s = self.scales
        if s.dtype == mx.float32:
            return s, self.biases
        s = s.astype(mx.float32)
        if "sc" not in self:
            out = s, s * -128.0
        else:
            out = ((s[..., None] * self.sc).reshape(s.shape[0], -1),
                   (-(self.biases.astype(mx.float32)[..., None] * self.m)).reshape(s.shape[0], -1))
        nb = 2 * out[0].size * 4
        if self.__dict__.get("_aff_ok", _AFF["order"] == "first") and _AFF["left"] >= nb:
            mx.eval(*out)
            _AFF["left"] -= nb
            _AFF["used"] += nb
            if _AFF_REPLACE:
                # D1 variant: promote to the existing full-precision representation.
                # Evaluation above must finish before releasing the compact inputs.
                self.scales, self.biases = out
                self.pop("sc", None)
                self.pop("m", None)
            else:
                object.__setattr__(self, "_aff", out)  # not a module parameter: not saved, not counted as a weight
        return out

    def __call__(self, x):
        s, b = self.affine()
        return mx.quantized_matmul(x, self.weight, s, b, transpose=True, group_size=GS, bits=self.bits).astype(x.dtype)

    def dense(self):
        s, b = self.affine()
        return mx.dequantize(self.weight, s, b, group_size=GS, bits=self.bits)


class RawLinear(nn.Module):
    """y = x W^T, W = `rows` rows of raw GGUF blocks (Metal matvec, one pass per vector); output in x's dtype."""

    def __init__(self, kind, raw, rows, cols):
        super().__init__()
        self.raw, self.kind, self.rows, self.cols = raw, kind, rows, cols

    def __call__(self, x):
        y = gk.matvec(self.kind, self.raw, x.reshape(-1, self.cols), self.rows)
        return y.reshape(*x.shape[:-1], self.rows).astype(x.dtype)


class F32Linear(nn.Module):
    """x W^T with an F32 weight (the shared-expert gate, F32 in the GGUF), output in x's dtype."""

    def __init__(self, w):
        super().__init__()
        self.weight = w

    def __call__(self, x):
        return (x.astype(mx.float32) @ self.weight.T).astype(x.dtype)


class PermIn(nn.Module):
    """inner(x[..., idx]): ssm_out with its input columns in the GGUF's value-head order."""

    def __init__(self, inner, idx):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_idx", mx.array(idx.astype(np.uint32)))

    def __call__(self, x):
        return self.inner(mx.take(x, self._idx, axis=-1))


# M-NC: F_NOCACHE (macOS) on the GGUF reads too, as on the experts (core/blobio.py): the dense weights are read once,
# the embedding and n-gram rows are scattered; through the page cache they only add memory pressure (swap).
# PT_GGUF_NOCACHE=1 turns it on (A/B against the default)
NOCACHE = os.environ.get("PT_GGUF_NOCACHE", "0") == "1"


def _open_ro(path):
    fd = os.open(str(path), os.O_RDONLY)
    if NOCACHE and sys.platform == "darwin":
        import fcntl
        fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
    return fd


class DiskEmbedding(nn.Module):
    """token_embd rows (BF16) read from the GGUF file per call (A7: the 1 GB table is not resident)."""

    def __init__(self, path, offset, dim, vocab):
        super().__init__()
        object.__setattr__(self, "_fd", _open_ro(path))
        self.off, self.dim, self.vocab = offset, dim, vocab
        self.reads = 0

    def rows(self, ids):
        """bf16 rows of the ids (any shape of ints) -> mx [*, dim]."""
        a = np.asarray(ids).astype(np.int64)
        u, inv = np.unique(a, return_inverse=True)
        assert u.size == 0 or (u[0] >= 0 and u[-1] < self.vocab), (u[:1], u[-1:])
        rb = self.dim * 2
        buf = np.empty((u.size, self.dim), np.uint16)
        for i, t in enumerate(u.tolist()):
            buf[i] = np.frombuffer(os.pread(self._fd, rb, self.off + t * rb), np.uint16)
        self.reads += u.size
        return mx.view(mx.array(buf), mx.bfloat16)[mx.array(inv.reshape(a.shape))]

    def __call__(self, ids):
        return self.rows(np.array(ids))

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            object.__setattr__(self, "_fd", None)


# ---- the loader ----

def _old_dense(mod):
    """The MLX checkpoint's weight of a Linear / QuantizedLinear / norm / array, dequantized, float32 numpy."""
    if isinstance(mod, mx.array):
        return np.array(mod.astype(mx.float32))
    if isinstance(mod, nn.QuantizedLinear):
        return np.array(mx.dequantize(mod.weight, mod.scales, mod.biases, group_size=mod.group_size,
                                      bits=mod.bits).astype(mx.float32))
    return np.array(mod.weight.astype(mx.float32))


def _cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


class _Src:
    """The GGUF file: tensor metadata (gguf-py) and raw bytes (pread)."""

    def __init__(self, path):
        import gguf
        self.gguf, self.path = gguf, str(path)
        r = gguf_index.read(self.path)
        self.t = {t.name: (int(t.data_offset), int(t.n_bytes), t.tensor_type.name, [int(x) for x in t.shape])
                  for t in r.tensors}
        del r
        self.fd = _open_ro(self.path)
        self.used = set()

    def raw(self, name):
        off, n, kind, shape = self.t[name]
        b = bytearray(n)
        mv, p = memoryview(b), 0
        while p < n:
            k = os.preadv(self.fd, [mv[p:]], off + p)
            if k <= 0:
                raise IOError(f"{name}: short read at {off + p}")
            p += k
        self.used.add(name)
        rows = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        a = np.frombuffer(b, np.uint8)
        if not a.any():  # a hole of a sparse / partial download reads as zeros (and would load as zero weights)
            raise IOError(f"{name}: {n} zero bytes at {off} (not downloaded?)")
        return a.reshape(rows, -1), kind, shape

    def dense(self, raw, kind):
        """gguf-py's dequantization of raw rows -> float32 [rows, cols]."""
        if kind in ("F32", "BF16", "F16"):
            dt = {"F32": np.float32, "F16": np.float16}.get(kind)
            if kind == "BF16":
                return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            return raw.view(dt).astype(np.float32)
        return np.asarray(self.gguf.quants.dequantize(raw, getattr(self.gguf.GGMLQuantizationType, kind)), np.float32)

    def close(self):
        os.close(self.fd)


def _linear_from(src, raw, kind, rows_idx=None, compact=True):
    """A module computing x W^T for raw GGUF rows (optionally a subset / reordering of the rows)."""
    if rows_idx is not None:
        raw = raw[rows_idx]
    rows = raw.shape[0]
    if kind in ("Q8_0", "Q4_K", "Q5_K"):
        cols = raw.shape[1] // (34 if kind == "Q8_0" else (144 if kind == "Q4_K" else 176)) * (32 if kind == "Q8_0" else 256)
        if not compact:
            q, s, b, bits = affine_of(kind, raw, rows, cols)
            return QLinear(mx.array(pack(q, bits)), mx.array(s), mx.array(b), bits)
        q, bits, d, dmin, sc, m = parts_of(kind, raw, rows, cols)
        if sc is None:
            return QLinear(mx.array(pack(q, bits)), mx.array(d), None, bits)
        return QLinear(mx.array(pack(q, bits)), mx.array(d), mx.array(dmin), bits, mx.array(sc), mx.array(m))
    if kind in ("Q6_K", "IQ4_XS"):
        cols = raw.shape[1] // gk.BLOCK_BYTES[kind] * gk.QK_K
        return RawLinear(kind, mx.array(np.ascontiguousarray(raw).reshape(-1)), rows, cols)
    w = src.dense(raw, kind)
    lin = nn.Linear(w.shape[1], rows, bias=False)
    lin.weight = mx.array(w).astype(mx.bfloat16)
    return lin


def _eff_dense(mod):
    """What a new module computes, as a dense float32 matrix [out, in] (for the checks)."""
    if isinstance(mod, PermIn):
        inner = _eff_dense(mod.inner)
        out = np.empty_like(inner)
        out[:, np.array(mod._idx)] = inner  # y = W_g x[idx] -> column idx[j] of the effective W is column j of W_g
        return out
    if isinstance(mod, QLinear):
        return np.array(mod.dense().astype(mx.float32))
    if isinstance(mod, RawLinear):
        eye = mx.eye(mod.cols, dtype=mx.float32)
        parts = [np.array(gk.matvec(mod.kind, mod.raw, eye[i:i + 256], mod.rows)) for i in range(0, mod.cols, 256)]
        return np.concatenate(parts, axis=0).T  # rows of W^T per basis vector
    return np.array(mod.weight.astype(mx.float32))


def value_head_perm(n_v, n_k):
    """perm[m] = the GGUF's index of MLX value head m."""
    r = n_v // n_k
    return np.array([(m % r) * n_k + m // r for m in range(n_v)])


def load_dense(model, gguf_path, check=False, log=print, big_check_rows=8192, compact=True, f32_norms=False):
    """Replace every non-expert weight of `model` (mlx_qwen4.Model, before MacEngine wraps the MoE blocks) with the
    GGUF's. compact: QLinear scales as stored (see QLinear); f32_norms: the folded norms stay F32 (see the module
    docstring). -> report: records (check=True), resident bytes of the new tensors, the checks that failed.
    Every parameter but the routed experts must be replaced: one left from the skeleton raises ValueError."""
    # the skeleton's arrays by name (references, not ids: a freed array's id can be reused by its replacement).
    # Unevaluated lazy arrays cost nothing to hold; in check mode the compared ones are evaluated (GBs in all), so
    # each is dropped from here once checked (release), just before it is replaced.
    before = {k: v for k, v in nn.utils.tree_flatten(model.parameters()) if ".switch_mlp." not in k}
    names = {id(v): k for k, v in before.items()}

    def release(old):
        for v in [old] if isinstance(old, mx.array) else [v for _, v in nn.utils.tree_flatten(old.parameters())]:
            before.pop(names.pop(id(v), None), None)
    if not gguf_path:
        raise ValueError("load_dense: no GGUF file given")
    src = _Src(gguf_path)
    a = model.args.text
    recs, new_bytes = [], [0]

    def note(name, target, old, new_mod=None, new_arr=None, ref=None, kind=None, norm=False, exact=False):
        """Checks of one replacement: old = the MLX module / array it replaces; ref = gguf-py's dequantization of the
        new tensor in the MLX layout."""
        if not check:
            return
        r = dict(name=name, target=target, kind=kind)
        o = _old_dense(old)
        n = new_arr if new_arr is not None else _eff_dense(new_mod)
        n = np.asarray(n, np.float32).reshape(o.shape)
        r["cos"] = round(_cos(n, o), 5)
        if norm or exact:
            nb = np.array(mx.array(n).astype(mx.bfloat16).astype(mx.float32))
            r["max_abs_after_bf16"] = float(np.abs(nb - o).max())
            r["ok"] = r["max_abs_after_bf16"] == 0.0
        else:
            r["ok"] = r["cos"] >= 0.98
        if ref is not None:  # the repacked / raw form against gguf-py
            ref = np.asarray(ref, np.float32).reshape(o.shape)
            r["fidelity_max_abs"] = float(np.abs(n - ref).max())
            r["fidelity_rel"] = r["fidelity_max_abs"] / (float(np.abs(ref).max()) + 1e-30)
            r["ok"] = r["ok"] and r["fidelity_rel"] < (1e-5 if isinstance(new_mod, RawLinear) else 1e-6)
        recs.append(r)
        release(old)
        if not r["ok"]:
            log(f"  C1 check FAILED: {r}")

    def lin(name, parent, attr, rows_idx=None, cols_idx=None):
        """GGUF matrix `name` -> parent.attr (a linear layer)."""
        raw, kind, shape = src.raw(name)
        mod = _linear_from(src, raw, kind, rows_idx, compact)
        if cols_idx is not None:
            mod = PermIn(mod, cols_idx)
        old = getattr(parent, attr)
        if check:
            ref = src.dense(raw if rows_idx is None else raw[rows_idx], kind)
            if cols_idx is not None:
                r2 = np.empty_like(ref)
                r2[:, cols_idx] = ref
                ref = r2
            note(name, attr, old, new_mod=mod, ref=ref, kind=kind)
        setattr(parent, attr, mod)
        new_bytes[0] += sum(v.nbytes for _, v in nn.utils.tree_flatten(mod.parameters()))
        return mod

    def vec(name, rows_idx=None):
        raw, kind, shape = src.raw(name)
        v = src.dense(raw, kind).reshape([int(x) for x in reversed(shape)] if len(shape) > 1 else -1)
        return v if rows_idx is None else v[rows_idx]

    def norm(name, mod, attr="weight", rows_idx=None):
        v = vec(name, rows_idx)
        old = getattr(mod, attr)
        new = mx.array(v.reshape(old.shape))
        # F32 and not exact in bf16 (the folded 1 + w norms): kept F32 as llama.cpp uses it; else the MLX dtype
        if not (f32_norms and src.t[name][2] == "F32" and not mx.array_equal(new.astype(mx.bfloat16).astype(mx.float32), new).item()):
            new = new.astype(old.dtype)
        note(name, attr, old, new_arr=v.reshape(old.shape), kind=src.t[name][2], norm=True)
        setattr(mod, attr, new)
        new_bytes[0] += new.nbytes

    dv, n_v, n_k, dk = a.linear_value_head_dim, a.linear_num_value_heads, a.linear_num_key_heads, a.linear_key_head_dim
    perm = value_head_perm(n_v, n_k)
    key_dim, value_dim = dk * n_k, dv * n_v
    v_rows = (perm[:, None] * dv + np.arange(dv)).ravel()  # MLX value channel c <- GGUF channel v_rows[c]
    qkv_rows = np.concatenate([np.arange(2 * key_dim), 2 * key_dim + v_rows])
    out_cols = (np.argsort(perm)[:, None] * dv + np.arange(dv)).ravel()  # x_gguf = x_mlx[out_cols]

    for L, layer in enumerate(model.layers):
        p = f"blk.{L}."
        for side, hc in (("attn", layer.attn_hyper_connection), ("ffn", layer.mlp_hyper_connection)):
            lin(p + f"hc_{side}_up.weight", hc, "input_mix_weight_up")
            lin(p + f"hc_{side}_down_inject.weight", hc, "input_mix_weight_down")
            norm(p + f"hc_{side}_norm.weight", hc.hc_norm)
        moe = layer.mlp
        # router: F32 in the GGUF, bf16 in MLX (equal after rounding: checked); kept in the MLX dtype
        g = vec(p + "ffn_gate_inp.weight")
        note(p + "ffn_gate_inp.weight", "mlp.gate", moe.gate, new_arr=g, kind="F32", exact=True)
        moe.gate.weight = mx.array(g).astype(moe.gate.weight.dtype)
        se = moe.shared_expert
        lin(p + "ffn_gate_shexp.weight", se, "gate_proj")
        lin(p + "ffn_up_shexp.weight", se, "up_proj")
        lin(p + "ffn_down_shexp.weight", se, "down_proj")
        sg = vec(p + "ffn_gate_inp_shexp.weight").reshape(1, -1)
        new_sg = F32Linear(mx.array(sg))
        note(p + "ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate", moe.shared_expert_gate, new_arr=sg, kind="F32")
        moe.shared_expert_gate = new_sg
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            raw, kind, shape = src.raw(p + "attn_qkv_gate.weight")
            conv_dim = 2 * key_dim + value_dim
            for attr, idx in (("in_proj_qkv", qkv_rows), ("in_proj_z", conv_dim + v_rows)):
                mod = _linear_from(src, raw, kind, idx, compact)
                if check:
                    note(p + "attn_qkv_gate.weight", attr, getattr(la, attr), new_mod=mod, ref=src.dense(raw[idx], kind),
                         kind=kind)
                setattr(la, attr, mod)
                new_bytes[0] += sum(v.nbytes for _, v in nn.utils.tree_flatten(mod.parameters()))
            ba = vec(p + "ssm_beta_alpha.weight")  # [2 n_v, d]: b rows then a rows, GGUF head order
            for attr, w in (("in_proj_b", ba[:n_v][perm]), ("in_proj_a", ba[n_v:][perm])):
                new = nn.Linear(w.shape[1], w.shape[0], bias=False)
                new.weight = mx.array(w).astype(mx.bfloat16)
                note(p + "ssm_beta_alpha.weight", attr, getattr(la, attr), new_arr=w, kind="BF16")
                setattr(la, attr, new)
                new_bytes[0] += new.weight.nbytes
            A = vec(p + "ssm_a")[perm]  # -exp(A_log)
            A_log = np.log(-A.astype(np.float64)).astype(np.float32)
            note(p + "ssm_a", "A_log", la.A_log, new_arr=A_log, kind="F32")
            la.A_log = mx.array(A_log)
            norm(p + "ssm_dt.bias", la, "dt_bias", rows_idx=perm)
            cw = vec(p + "ssm_conv1d.weight")[qkv_rows]  # [channels, kernel]
            note(p + "ssm_conv1d.weight", "conv1d", la.conv1d, new_arr=cw.reshape(la.conv1d.weight.shape), kind="F32")
            la.conv1d.weight = mx.array(cw.reshape(la.conv1d.weight.shape)).astype(la.conv1d.weight.dtype)
            norm(p + "ssm_norm.weight", la.norm)
            lin(p + "ssm_out.weight", la, "out_proj", cols_idx=out_cols)
        else:
            sa = layer.self_attn
            lin(p + "attn_q.weight", sa, "q_proj")
            lin(p + "attn_k.weight", sa, "k_proj")
            lin(p + "attn_v.weight", sa, "v_proj")
            lin(p + "attn_output.weight", sa, "o_proj")
            norm(p + "attn_q_norm.weight", sa.q_norm)
            norm(p + "attn_k_norm.weight", sa.k_norm)
            ix = sa.indexer
            qk = np.concatenate([vec(p + "indexer.q_proj.weight"), vec(p + "indexer.k_proj.weight")], axis=0)
            new = nn.Linear(qk.shape[1], qk.shape[0], bias=False)
            new.weight = mx.array(qk).astype(mx.bfloat16)
            note(p + "indexer.{q,k}_proj.weight", "index_qk_proj", ix.index_qk_proj, new_arr=qk, kind="BF16")
            ix.index_qk_proj = new
            new_bytes[0] += new.weight.nbytes
            norm(p + "indexer.q_norm.weight", ix.q_layernorm)
            norm(p + "indexer.k_norm.weight", ix.k_layernorm)
        if layer.ple is not None:
            pl = layer.ple
            lin(p + "ple_key.weight", pl, "key_proj")
            lin(p + "ple_value.weight", pl, "value_proj")
            for n_, m_ in (("ple_norm_key", pl.norm_key), ("ple_norm_query", pl.norm_query), ("ple_norm_conv", pl.norm_conv)):
                norm(p + n_ + ".weight", m_)
            cw = vec(p + "ple_conv1d.weight")
            note(p + "ple_conv1d.weight", "ple.conv1d", pl.conv1d, new_arr=cw.reshape(pl.conv1d.weight.shape), kind="BF16")
            pl.conv1d.weight = mx.array(cw.reshape(pl.conv1d.weight.shape)).astype(pl.conv1d.weight.dtype)
    top = model.model
    hcm = top.hyper_connection_mixer
    lin("output_hc_up.weight", hcm, "input_mix_weight_up")
    lin("output_hc_down.weight", hcm, "input_mix_weight_down")
    norm("output_hc_norm.weight", hcm.hc_norm)
    # lm_head (Q6_K, 400 MB raw): checked on a slice of rows (the full dense check would need 2 GB)
    raw, kind, shape = src.raw("output.weight")
    head = _linear_from(src, raw, kind)
    if check:
        n = big_check_rows
        sl = _linear_from(src, raw[:n], kind)
        old = model.lm_head
        o = _old_dense(old)[:n] if not isinstance(old, nn.QuantizedLinear) else np.array(
            mx.dequantize(old.weight[:n], old.scales[:n], old.biases[:n], group_size=old.group_size,
                          bits=old.bits).astype(mx.float32))
        e = _eff_dense(sl)
        ref = src.dense(raw[:n], kind)
        recs.append(dict(name="output.weight", target="lm_head", kind=kind, rows_checked=n, cos=round(_cos(e, o), 5),
                         fidelity_rel=float(np.abs(e - ref).max() / np.abs(ref).max())))
        recs[-1]["ok"] = recs[-1]["cos"] >= 0.98 and recs[-1]["fidelity_rel"] < 1e-5
        release(old)
        del old, o
    model.lm_head = head
    new_bytes[0] += sum(v.nbytes for _, v in nn.utils.tree_flatten(head.parameters()))
    off, nbytes, kind, shape = src.t["token_embd.weight"]
    assert kind == "BF16", kind
    emb = DiskEmbedding(src.path, off, shape[0], shape[1])
    if check:
        ids = np.random.default_rng(0).integers(0, shape[1], 4096)
        e = np.array(emb.rows(ids).astype(mx.float32))
        o = np.array(top.embed_tokens(mx.array(ids)).astype(mx.float32))
        recs.append(dict(name="token_embd.weight", target="embed_tokens (4096 random rows)", kind=kind,
                         cos=round(_cos(e, o), 5)))
        recs[-1]["ok"] = recs[-1]["cos"] >= 0.98
        release(top.embed_tokens)
    src.used.add("token_embd.weight")
    top.embed_tokens = emb
    n_layers = len(model.layers)  # the blocks past the model's layers (MTP / nextn) are not loaded

    def skipped(n):
        b = re.match(r"blk\.(\d+)\.", n)
        return n.endswith("_exps.weight") or (b is not None and int(b.group(1)) >= n_layers)

    unused = sorted(n for n in src.t if n not in src.used and not skipped(n))
    src.close()
    if unused:
        raise ValueError(f"GGUF tensors not mapped: {unused[:10]} ({len(unused)})")
    left = sorted(k for k, v in nn.utils.tree_flatten(model.parameters())
                  if ".switch_mlp." not in k and before.get(k) is v)
    before.clear()
    names.clear()
    if left:
        raise ValueError(f"parameters not replaced by the GGUF: {left[:10]} ({len(left)})")
    return dict(records=recs, new_resident_bytes=new_bytes[0], failed=[r for r in recs if not r.get("ok", True)])


_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def ngram_head_meta(path):
    """(head_offsets, head_vocab_sizes) of the n-gram table from a GGUF's metadata (qwen4exp.ple.head_offsets /
    head_vocab_sizes: in the main GGUF's first split), or None if the file has none. A later split's path is
    answered from its first split."""
    path = str(path)
    m = _SPLIT.search(path)
    if m and m.group(1) != "00001":
        first = path[:m.start()] + f"-00001-of-{m.group(2)}.gguf"
        if os.path.exists(first):
            path = first
    return gguf_index.read(path).heads


class GGUFNGram(NGramHash):
    """The PLE layer's hashed n-gram rows read from DASLab's n-gram GGUF (Qwen4-35B-A3B-ngram-Q8_0.gguf, as llama.cpp):
    one table per_layer_token_embd.weight, GGUF shape [dim, rows], Q8_0 (per row dim / 32 blocks of fp16 d + 32 int8 q,
    w = d q), head h at rows head_offsets[h] + id (head sizes = the hash primes; a few padding rows at the end).
    The offsets and sizes are metadata: taken from the n-gram file if it has them, else from meta_gguf (the main GGUF:
    MacEngine passes it), and checked against the hash primes. With no main GGUF at all (MLX weights and experts, only
    the n-gram rows from the GGUF) the offsets are the running sum of the primes, which is what that metadata holds
    (checked on the PC: analysis/p12_swap_attrib.py). Same interface as mlx_qwen4.NGramReader (table_rows / start /
    finish / embed / close, events); output [B, T, heads * dim] bf16, heads in the same order."""

    def __init__(self, path, a, ple_index, threads=8, meta_gguf=None):
        from concurrent.futures import ThreadPoolExecutor
        super().__init__(a, ple_index)
        r = gguf_index.read(path)
        t = next((x for x in r.tensors if x.name == "per_layer_token_embd.weight"), None)
        if t is None:
            raise ValueError(f"{path}: no per_layer_token_embd.weight (not the n-gram GGUF)")
        kind, shape, self.base = t.tensor_type.name, [int(x) for x in t.shape], int(t.data_offset)
        del r, t
        if kind != "Q8_0" or len(shape) != 2 or shape[0] != self.dim or self.dim % 32:
            raise ValueError(f"n-gram table: {kind} {shape}, expected Q8_0 [{self.dim}, rows], dim a multiple of 32")
        self.rb = self.dim // 32 * 34  # bytes of one row
        self.rows_total = shape[1]
        lo, hi = self.head_lo, self.head_lo + self.heads
        derived = self.rows_before + np.concatenate([[0], np.cumsum(self.sizes)[:-1]])
        meta = ngram_head_meta(path) or (ngram_head_meta(meta_gguf) if meta_gguf else None)
        if meta is None:
            if meta_gguf:
                raise ValueError(f"no n-gram head offsets (qwen4exp.ple.head_offsets) in {path} or {meta_gguf}")
            self.offs = derived.astype(np.int64)
        else:
            offs, sizes = meta
            if len(offs) != len(sizes) or len(sizes) < hi or sizes[lo:hi] != self.sizes.tolist():
                raise ValueError(f"n-gram head sizes in the GGUF metadata {sizes[lo:hi]} differ from the hash primes "
                                 f"{self.sizes.tolist()}")
            self.offs = np.array(offs[lo:hi], np.int64)
        self.offsets_from_metadata = meta is not None
        if self.offs.min() < 0 or int((self.offs + self.sizes).max()) > self.rows_total:
            raise ValueError(f"n-gram table of {self.rows_total} rows is shorter than its heads "
                             f"(offsets {self.offs.tolist()}, sizes {self.sizes.tolist()})")
        if os.path.getsize(path) < self.base + self.rows_total * self.rb:
            raise ValueError(f"{path}: shorter than its n-gram table (partial download?)")
        self.fd = _open_ro(path)
        self.pool = ThreadPoolExecutor(threads)

    def start(self, rows):
        """Queue the reads of rows [B, T, heads] on the pool -> what finish() takes."""
        B, T, Hh = rows.shape
        flat = rows.reshape(-1, Hh).astype(np.int64)
        N, rb, fd = flat.shape[0], self.rb, self.fd
        buf = np.empty((N, Hh, rb), np.uint8)
        off = self.base + (flat + self.offs[None, :Hh]) * rb

        def head(h):
            for j, o in enumerate(off[:, h].tolist()):
                b = os.pread(fd, rb, o)
                if len(b) != rb:
                    raise IOError(f"n-gram row: short read at {o}")
                buf[j, h] = np.frombuffer(b, np.uint8)

        ev = None
        if self.events is not None:  # C3 traces: [t_start, t_done (finish), rows, bytes] per call
            ev = [time.perf_counter_ns(), 0, N * Hh, N * Hh * rb]
            self.events.append(ev)
        return (B, T, Hh), buf, [self.pool.submit(head, h) for h in range(Hh)], ev

    def finish(self, started):
        """Wait for the reads of start() -> embeddings [B, T, heads * dim] (bf16), as NGramReader.finish."""
        (B, T, Hh), buf, futs, ev = started
        for f in futs:
            f.result()
        if ev is not None:
            ev[1] = time.perf_counter_ns()
        self.rows_read += B * T * Hh
        b = buf.reshape(B * T * Hh, self.dim // 32, 34)
        d = np.ascontiguousarray(b[..., :2]).view(np.float16).astype(np.float32)  # [rows, blocks, 1]
        w = np.ascontiguousarray(b[..., 2:]).view(np.int8).astype(np.float32) * d  # as gguf-py: d q in fp32
        return mx.array(w.reshape(B, T, Hh * self.dim)).astype(mx.bfloat16)

    def close(self):
        self.pool.shutdown()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
