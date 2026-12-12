"""Qwen4-MoE (35B-A3B, text only) in MLX for the Mac engine (fast_mlx.MacEngine).

Adapted from mlx-lm's qwen4_exp model (ml-explore/mlx-lm main, models/qwen4_exp, and PR #2140 "Add Qwen4 MoE", which
maps model_type qwen4_moe to it; MIT license, Copyright (c) 2026 Apple Inc.) to the installed mlx-lm 0.32.x and to
PocketTitan:
- the n-gram tables (16 hash heads, ~11.5 GB at 4 bits) are never loaded: NGramReader reads the 16 rows of each token
  from the safetensors files (as torch_qwen4.NGram on the PC) and dequantizes them;
- QSA indexer (A2) as mlx-lm's QSAIndexer, masked path only (the 8-bit KV cache goes through the quantized SDPA with
  a dense mask): up to indexer_budget (2048) visible tokens it selects every past token and attention is causal; each
  attention layer's cache is an AttnCache (keys/values, then the indexer's raw keys with the block keys as values);
- the routed experts are not in the (slim) checkpoint: MacEngine replaces each mlp with StreamMoE.
The checkpoint (mlx-community/Qwen4-35B-A3B-4bit-text) is already in mlx-lm's layout: norms stored as 1 + w, block
inject merged into input_mix_weight_down, one n-gram table per head.

    from pockettitan import mlx_qwen4
    model, config = mlx_qwen4.load("models/Qwen4-35B-A3B-4bit-text")   # experts left out (lazy, never evaluated)
"""
import json
import math
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, create_ssm_mask, scaled_dot_product_attention
import mlx_lm.models.cache as _mc
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.switch_layers import SwitchGLU

FULL = ("full_attention", "indexed_attention")  # transformers saves the QSA layers as "indexed_attention"


# ---------------------------------------------------------------------------------------------------------- config
@dataclass
class TextArgs(BaseModelArgs):
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_parameters: dict
    eos_token_id: Any
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    hc_count: int
    hc_lowrank: int
    indexer_budget: int
    indexer_compress_ratio: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ple_embed_dim: int
    ple_layer_ids: list
    ple_conv_kernel_size: int = 4
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_kv_heads: int = 1
    seed: int = 1234  # config.json has no `seed` (n-gram hash)
    layer_types: list = field(default_factory=list)
    full_attention_interval: int = 4
    output_gate_type: Any = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False

    def __post_init__(self):
        self.rope_theta = float(self.rope_parameters["rope_theta"])
        self.partial_rotary_factor = float(self.rope_parameters.get("partial_rotary_factor", 1.0))
        self.output_gate_type = self.output_gate_type or self.hidden_act
        if not self.layer_types:
            k = self.full_attention_interval
            self.layer_types = ["full_attention" if (i + 1) % k == 0 else "linear_attention"
                                for i in range(self.num_hidden_layers)]
        self.layer_types = ["full_attention" if t in FULL else t for t in self.layer_types]
        if isinstance(self.eos_token_id, list):
            self.eos_token_id = self.eos_token_id[0]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict

    def __post_init__(self):
        self.text = TextArgs.from_dict(self.text_config)


# ---------------------------------------------------------------------------------------------------------- layers
class RMSNorm(nn.Module):
    """RMSNorm, optionally per `group_size` slice; `weight` holds the folded 1 + w. Output in x's dtype (an F32
    weight, gguf_dense: computed in fp32, the stream stays bf16)."""

    def __init__(self, dim, group_size=None, eps=1e-6):
        super().__init__()
        self.weight = mx.ones(dim)
        self.eps, self.group_size = eps, group_size

    def __call__(self, x):
        if self.group_size is None:
            return mx.fast.rms_norm(x, self.weight, eps=self.eps).astype(x.dtype)
        shape = x.shape
        y = mx.fast.rms_norm(x.reshape(*shape[:-1], -1, self.group_size), None, eps=self.eps).reshape(shape)
        return (y * self.weight).astype(x.dtype)


class RMSNormGated(nn.Module):
    def __init__(self, dim, activation, eps=1e-6):
        super().__init__()
        self.weight = mx.ones(dim)
        self.eps, self.activation = eps, activation

    def __call__(self, x, gate):
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        return (mx.fast.rms_norm(x, self.weight, eps=self.eps) * act(gate.astype(mx.float32))).astype(x.dtype)


def _keep_last(x, n, lengths):
    """The last n steps of x; a right padded row ends at its length."""
    if lengths is None:
        return mx.contiguous(x[:, -n:])  # a copy: a slice would keep all of x alive in the cache
    positions = mx.clip(lengths, 0, x.shape[1] - n)[:, None] + mx.arange(n)
    if x.ndim == 3:
        positions = positions[..., None]
    return mx.take_along_axis(x, positions, axis=1)


class GatedDeltaNet(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.n_v, self.n_k = a.linear_num_value_heads, a.linear_num_key_heads
        self.dk, self.dv = a.linear_key_head_dim, a.linear_value_head_dim
        self.key_dim, self.value_dim = self.dk * self.n_k, self.dv * self.n_v
        self.conv_kernel_size = a.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        d = a.hidden_size
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, bias=False, kernel_size=self.conv_kernel_size,
                                groups=self.conv_dim, padding=0)
        self.in_proj_qkv = nn.Linear(d, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(d, self.n_v, bias=False)
        self.in_proj_a = nn.Linear(d, self.n_v, bias=False)
        self.dt_bias = mx.ones(self.n_v)
        self.A_log = mx.zeros(self.n_v)
        self.norm = RMSNormGated(self.dv, activation=a.output_gate_type, eps=a.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, d, bias=False)

    def __call__(self, x, mask=None, cache=None):
        B, S, _ = x.shape
        mixed_qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        conv_state = (cache[0] if (cache is not None and cache[0] is not None)
                      else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype))
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache[0] = _keep_last(conv_input, self.conv_kernel_size - 1, cache.lengths)
            if _EVAL_CONV and S > 1:  # M1: a lazy slice keeps all of conv_input (S x conv_dim) alive until the next chunk
                mx.eval(cache[0])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)
        q, k = normalize_qk(q, k, inv_scale=self.dk ** -0.5, eps=1e-6)
        state = cache[1] if cache is not None else None
        out, state = gated_delta_update(q, k, v, a=a, b=b, A_log=self.A_log, dt_bias=self.dt_bias, state=state,
                                        mask=mask, use_kernel=not self.training)
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))


class AttnCache(CacheList):
    """An attention layer's cache: [0] keys and values (KVCache or QuantizedKVCache), [1] the QSA indexer's KVCache
    (raw index keys; the values hold each complete block's key at the block's last row). Trim, snapshots and saved
    prompts cover both."""

    @property
    def offset(self):
        return self.caches[0].offset


setattr(_mc, "AttnCache", AttnCache)  # load_prompt_cache finds cache classes by name in mlx_lm.models.cache


_TOPK_KEY_BLOCK = 4096


# the scale question of the +0.66 % PPL gap to llama.cpp (whose residual stream is fp32): the hyper-connection streams
# kept in fp32, every sublayer still fed bf16 (PT_FP32_STREAM=1; off by default, an experiment)
FP32_STREAM = os.environ.get("PT_FP32_STREAM", "0") == "1"
QSA_RECORD = None  # a list: QSAIndexer appends (offset, picked block ids [S, k] int16, -1 = no block: fewer than k
# complete blocks before the query) per call (bench/mac_qsa_trace.py)


class QSAIndexer(nn.Module):
    """Select, per query, a budget of compressed key blocks (mlx-lm qwen4_exp, without left padding)."""

    def __init__(self, a: TextArgs):
        super().__init__()
        self.n_heads, self.head_dim = a.indexer_n_heads, a.indexer_head_dim
        self.token_budget, self.compress_ratio = a.indexer_budget, a.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(a.hidden_size, (self.n_heads + a.indexer_kv_heads) * self.head_dim, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=a.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=a.rms_norm_eps)
        rotary_dim = int(a.head_dim * a.partial_rotary_factor)
        self.rope = nn.RoPE(rotary_dim, base=a.rope_theta)
        self.block_rope = nn.RoPE(rotary_dim, base=a.rope_theta, scale=self.compress_ratio)  # block n at n * r

    def _update_cache(self, raw_k, cache):
        """Raw keys into the cache (all of them returned); each new row's value = key of the block ending at it."""
        S, r = raw_k.shape[1], self.compress_ratio
        keys = cache.update_and_fetch(raw_k[:, None], raw_k[:, None])[0][:, 0]
        n = keys.shape[1]
        start = n - S - (r - 1)
        rows = keys[:, max(start, 0):]
        if start < 0:
            rows = mx.pad(rows, [(0, 0), (-start, 0), (0, 0)])
        B, m, d = rows.shape
        windows = mx.as_strided(rows, (B, S, r, d), (m * d, d, d, 1))
        pooled = windows.astype(mx.float32).mean(axis=2).astype(keys.dtype)
        block_keys = self.rope(self.k_layernorm(pooled), offset=start)  # RoPE at the block's first token
        cache.values[..., n - S:n, :] = block_keys[:, None]
        return keys

    def __call__(self, x, cache=None):
        """(token positions [B, S, (k + 1) r], valid mask) of each query: the picked blocks, then its own partial
        block; None when every visible token fits the budget (causal attention)."""
        B, S, _ = x.shape
        r = self.compress_ratio
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.head_dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
        raw_k = qk[..., split:].reshape(B, S, self.head_dim)  # one key head
        offset = cache.offset if cache is not None else 0
        if cache is not None:
            raw_k = self._update_cache(raw_k, cache)
        kv_len = raw_k.shape[1]
        if kv_len <= self.token_budget:
            return None
        n_blocks = kv_len // r
        if cache is None:
            blocks = raw_k[:, :n_blocks * r].reshape(B, n_blocks, r, self.head_dim)
            block_keys = self.block_rope(self.k_layernorm(blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)))
        else:
            block_keys = cache.values[:, 0, r - 1:n_blocks * r:r]
        q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
        n_complete = mx.broadcast_to((offset + 1 + mx.arange(S)) // r, (B, S))
        all_visible = offset + 1 >= n_blocks * r
        k = min(self.block_topk, n_blocks)
        step = n_blocks if S <= 16 else max(_TOPK_KEY_BLOCK, k)

        def pick(q, nc):  # the k best blocks of each query row (every operation is per row)
            best = ids = None
            for s0 in range(0, n_blocks, step):
                kb = block_keys[:, s0:s0 + step]
                if best is not None:
                    kb = mx.depends(kb, best)
                scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
                scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)
                cols = mx.arange(s0, s0 + kb.shape[1])
                if not all_visible:
                    scores = mx.where(cols < nc[..., None], scores, -mx.inf)
                cols = mx.broadcast_to(cols, scores.shape)
                if best is not None:
                    scores = mx.concatenate([best, scores], axis=-1)
                    cols = mx.concatenate([ids, cols], axis=-1)
                top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
                best = mx.take_along_axis(scores, top, axis=-1)
                ids = mx.take_along_axis(cols, top, axis=-1)
            return best, ids
        if _IDX_ROWS and S > _IDX_ROWS:  # M-RAM6 3: a long prompt chunk in slices of query rows, each evaluated before
            parts = []  # the next: the [heads, rows, blocks] fp32 scores no longer grow with the chunk
            for r0 in range(0, S, _IDX_ROWS):
                b_, i_ = pick(q[:, :, r0:r0 + _IDX_ROWS], n_complete[:, r0:r0 + _IDX_ROWS])
                mx.eval(b_, i_)
                parts.append((b_, i_))
            best = mx.concatenate([p[0] for p in parts], axis=1)
            ids = mx.concatenate([p[1] for p in parts], axis=1)
        else:
            best, ids = pick(q, n_complete)
        if QSA_RECORD is not None:  # C3.1 / item 24: the picked blocks of every query (a sync: recording runs only)
            QSA_RECORD.append((offset, np.array(mx.where(best > -mx.inf, ids, -1)[0].astype(mx.int16))))
        ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
        picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (tok <= mx.arange(kv_len - S, kv_len)[:, None])
        return mx.minimum(tok, kv_len - 1), valid


def _key_mask(tok, valid, kv_len):
    """The selection as a dense mask [B, 1, S, kv_len]."""
    B, S, _ = tok.shape
    tok = mx.where(valid, tok, kv_len)  # the other positions go to a dropped column
    keep = mx.zeros((B, S, kv_len + 1), dtype=mx.bool_)
    return mx.put_along_axis(keep, tok, mx.array(True), axis=-1)[:, None, :, :kv_len]


_ATTN_SCORE_BYTES = int(os.environ.get("PT_ATTN_SCORE_MB", "256")) << 20  # attention scores of one slice of queries
_IDX_ROWS = int(os.environ.get("PT_IDX_ROWS", "0"))  # M-RAM6 3: QSA indexer query rows per slice (0: the whole chunk)
_MASK_SLICED = os.environ.get("PT_MASK_SLICED", "0") == "1"  # M-RAM6 3: the selection mask built per slice of queries
_EVAL_CONV = os.environ.get("PT_EVAL_CONV", "1") == "1"  # M1 (default since batch 4: 14k peak -24 %, ids identical)


class Attention(nn.Module):
    """Gated full attention with the QSA indexer (masked path)."""

    def __init__(self, a: TextArgs):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = a.num_attention_heads, a.num_key_value_heads, a.head_dim
        self.scale = self.head_dim ** -0.5
        d = a.hidden_size
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim * 2, bias=False)  # also carries the output gate
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=a.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=a.rms_norm_eps)
        self.rope = nn.RoPE(int(a.head_dim * a.partial_rotary_factor), base=a.rope_theta)
        self.indexer = QSAIndexer(a)

    def __call__(self, x, mask=None, cache=None):
        B, S, _ = x.shape
        kv_cache, idx_cache = (cache[0], cache[1]) if cache is not None else (None, None)
        offset = kv_cache.offset if kv_cache is not None else 0
        q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if kv_cache is not None:
            k, v = kv_cache.update_and_fetch(k, v)
        selection = self.indexer(x, idx_cache)
        kv_len = (k[0] if hasattr(kv_cache, "bits") else k).shape[2]
        sel_rows = None
        if selection is not None and _MASK_SLICED and S > 16:
            sel_rows, mask = selection, None  # built per slice below: [S, kv_len] bool never whole
        elif selection is not None:
            mask = _key_mask(*selection, kv_len)  # causal, no padding: replaces `mask`
        elif kv_cache is not None:  # nothing reads the indexer cache yet: keep its graph from growing
            kv_cache.keys = mx.depends(kv_cache.keys, (idx_cache.keys, idx_cache.values))
        # the scores are [heads, S, kv_len] (and the mask / softmax copies): a long prompt chunk goes in slices of
        # queries, each evaluated before the next, so the peak does not grow with S (same rows, same results)
        rows = max(16, _ATTN_SCORE_BYTES // (self.n_heads * kv_len * 8))
        if S <= rows:
            if sel_rows is not None:
                mask = _key_mask(*sel_rows, kv_len)
            out = scaled_dot_product_attention(q, k, v, cache=kv_cache, scale=self.scale, mask=mask)
        else:
            if isinstance(mask, str):  # "causal"
                mask = (mx.arange(kv_len - S, kv_len)[:, None] >= mx.arange(kv_len))[None, None]
            outs = []
            for s0 in range(0, S, rows):
                m_ = None if mask is None else mask[:, :, s0:s0 + rows]
                if sel_rows is not None:
                    m_ = _key_mask(sel_rows[0][:, s0:s0 + rows], sel_rows[1][:, s0:s0 + rows], kv_len)
                o = scaled_dot_product_attention(q[:, :, s0:s0 + rows], k, v, cache=kv_cache, scale=self.scale,
                                                 mask=m_)
                mx.eval(o)
                outs.append(o)
            out = mx.concatenate(outs, axis=2)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoeBlock(nn.Module):
    """As mlx-lm's (router in fp32, softmax of the top-k logits = renormalized top-k); MacEngine replaces it."""
    route_fp32 = True

    def __init__(self, a: TextArgs):
        super().__init__()
        self.top_k = a.num_experts_per_tok
        self.norm_topk_prob = True
        self.gate = nn.Linear(a.hidden_size, a.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(a.hidden_size, a.moe_intermediate_size, a.num_experts)
        self.shared_expert = MLP(a.hidden_size, a.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(a.hidden_size, 1, bias=False)

    def __call__(self, x):
        logits = self.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., :self.top_k]
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
        return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)


# ------------------------------------------------------------------------------------------------- n-gram (disk)
_M64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_PRIME_1 = 10007


def _splitmix64(v):
    v = (v + _GAMMA) & _M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _M64
    return (v ^ (v >> 31)) & _M64


def _primes_from(start, count):
    out, p = [], start
    while len(out) < count:
        if p > 1 and all(p % d for d in range(2, math.isqrt(p) + 1)):
            out.append(p)
        p += 1
    return out


def _st_headers(path):
    """tensor name -> (file, absolute byte offset, dtype, shape) from the safetensors headers."""
    out = {}
    for fn in sorted(Path(path).glob("*.safetensors")):
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                out[k] = (str(fn), 8 + n + v["data_offsets"][0], v["dtype"], v["shape"])
    return out


class NGramHash:
    """The hashing of one PLE layer's n-grams (as mlx-lm's): token history -> table rows, one per head. The readers
    of the rows (NGramReader: the MLX checkpoint; gguf_dense.GGUFNGram: DASLab's n-gram GGUF) add start / finish."""

    events = None  # C3 traces: a list -> n-gram read calls

    def __init__(self, a, ple_index):
        self.n, self.hp, self.eos = a.ngram_size, a.heads_per_ngram, a.eos_token_id
        self.heads = (self.n - 1) * self.hp
        self.dim = a.ple_embed_dim // self.heads
        primes = _primes_from(a.ngram_vocab_size_base, (ple_index + 1) * self.heads)
        self.head_lo = ple_index * self.heads  # this layer's first head among the heads of all the PLE layers
        self.rows_before = int(sum(primes[:self.head_lo]))  # table rows of the PLE layers before this one
        self.sizes = np.array(primes[self.head_lo:], dtype=np.int64)
        half = max(1, ((1 << 63) - 1) // a.vocab_size // 2)  # token * multiplier fits in int64
        seed = a.seed + _PRIME_1 * ple_index
        self.mults = [2 * (_splitmix64((seed + _GAMMA * (s + 1)) & _M64) % half) + 1 for s in range(self.n)]
        self.rows_read = 0

    def table_rows(self, history):
        """history int64 [B, n - 1 + T] (EOS before the start) -> table rows [B, T, heads] (as mlx-lm's)."""
        n, eos = self.n, self.eos
        new = history.shape[1] - (n - 1)
        toks = [history[:, n - 1:], history[:, n - 2:n - 2 + new]]
        for s in range(2, n):  # nothing is read past an EOS
            toks.append(np.where(toks[-1] == eos, eos, history[:, n - 1 - s:n - 1 - s + new]))
        mixed, rows = toks[0] * np.int64(self.mults[0]), []
        for s in range(1, n):
            mixed = mixed ^ (toks[s] * np.int64(self.mults[s]))
            lo = (s - 1) * self.hp
            rows.append(mixed[..., None] % self.sizes[lo:lo + self.hp])
        return np.concatenate(rows, -1)

    def embed(self, rows):
        """rows [B, T, heads] -> embeddings [B, T, heads * dim] (bf16)."""
        return self.finish(self.start(rows))


class NGramReader(NGramHash):
    """Hashed n-gram embedding of one PLE layer, rows read from the safetensors files on demand (os.pread, through
    the page cache): per token (ngram_size - 1) * heads_per_ngram rows of codes, scales and biases."""

    def __init__(self, path, a: TextArgs, layer_idx, ple_index, quant, threads=8):
        super().__init__(a, ple_index)
        base = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding."
        where, self.fds, self.loc = _st_headers(path), {}, []
        for h, size in enumerate(self.sizes.tolist()):
            o = quant.get(f"{base}{h}", {}) if isinstance(quant.get(f"{base}{h}"), dict) else {}
            bits, gs = o.get("bits", quant["bits"]), o.get("group_size", quant["group_size"])
            if h and (bits, gs) != (self.bits, self.gs):
                raise ValueError("n-gram tables with different quantization are not supported")
            self.bits, self.gs = bits, gs
            want = dict(weight=("U32", self.dim * bits // 32), scales=("BF16", self.dim // gs),
                        biases=("BF16", self.dim // gs))
            row = {}
            for x, (dt, cols) in want.items():
                fn, off, d, shape = where.get(f"{base}{h}.{x}", (None, 0, "missing", []))
                if d != dt or list(shape) != [size, cols]:
                    raise ValueError(f"{base}{h}.{x}: expected {dt} {[size, cols]}, found {d} {list(shape)}")
                if fn not in self.fds:
                    self.fds[fn] = os.open(fn, os.O_RDONLY)
                row[x] = (self.fds[fn], off, cols * (4 if dt == "U32" else 2))
            self.loc.append(row)
        self.pool = ThreadPoolExecutor(threads)

    def start(self, rows):
        """Queue the reads of rows [B, T, heads] on the pool -> what finish() takes (the same reads as before, in
        parallel also for one token: 4.7 -> 1.1 ms, cold rows)."""
        B, T, Hh = rows.shape
        flat = rows.reshape(-1, Hh)
        N = flat.shape[0]
        buf = {x: np.empty((N, Hh, self.loc[0][x][2]), np.uint8) for x in ("weight", "scales", "biases")}

        def head(h):
            for x, (fd, off, nb) in self.loc[h].items():
                dst = buf[x]
                for j, r in enumerate(flat[:, h].tolist()):
                    dst[j, h] = np.frombuffer(os.pread(fd, nb, off + r * nb), np.uint8)

        ev = None
        if self.events is not None:  # C3 traces: [t_start, t_done (finish), rows, bytes] per call
            ev = [time.perf_counter_ns(), 0, N * Hh, N * Hh * sum(v[2] for v in self.loc[0].values())]
            self.events.append(ev)
        return (B, T, Hh), buf, [self.pool.submit(head, h) for h in range(Hh)], ev

    def finish(self, started):
        """Wait for the reads of start() -> embeddings [B, T, heads * dim] (bf16)."""
        (B, T, Hh), buf, futs, ev = started
        for f in futs:
            f.result()
        if ev is not None:  # this call's own row (also when start() calls overlap)
            ev[1] = time.perf_counter_ns()
        self.rows_read += B * T * Hh
        w = mx.array(buf["weight"].view(np.uint32))
        s = mx.array(buf["scales"].view(np.uint16)).view(mx.bfloat16)
        b = mx.array(buf["biases"].view(np.uint16)).view(mx.bfloat16)
        e = mx.dequantize(w, s, b, group_size=self.gs, bits=self.bits)  # [N, heads, dim]
        return e.reshape(B, T, Hh * self.dim)

    def close(self):
        self.pool.shutdown()
        for fd in self.fds.values():
            os.close(fd)
        self.fds = {}


class PLELayer(nn.Module):
    def __init__(self, a: TextArgs, ple_index):
        super().__init__()
        self.d, self.hc = a.hidden_size, a.hc_count
        hc_dim = self.d * self.hc
        self.ple_index = ple_index
        self.ngram = None  # NGramReader, attached by load() (not a parameter)
        k, dilation = a.ple_conv_kernel_size, a.ngram_size
        self.short_conv_state_len = (k - 1) * dilation
        self.key_proj = nn.Linear(a.ple_embed_dim, hc_dim, bias=False)
        self.value_proj = nn.Linear(a.ple_embed_dim, self.d, bias=False)
        self.norm_key = RMSNorm(hc_dim, group_size=self.d, eps=a.rms_norm_eps)
        self.norm_query = RMSNorm(hc_dim, group_size=self.d, eps=a.rms_norm_eps)
        self.norm_conv = RMSNorm(hc_dim, group_size=self.d, eps=a.rms_norm_eps)
        self.conv1d = nn.Conv1d(hc_dim, hc_dim, kernel_size=k, groups=hc_dim, dilation=dilation, bias=False)

    def start(self, ids, cache):
        """This call's n-gram rows (known from the ids alone), their reads queued -> `started` for __call__."""
        g = self.ngram
        n, eos = g.n, g.eos
        # cache slot 3 holds token ^ eos (as mlx-lm: zeros read as EOS)
        if cache is not None and cache[3] is not None:
            prev = np.array(cache[3]).astype(np.int64) ^ eos
        else:
            prev = np.full((ids.shape[0], n - 1), eos, np.int64)
        hist = np.concatenate([prev, np.array(ids).astype(np.int64)], axis=1)
        if cache is not None:
            cache[3] = mx.array((hist[:, -(n - 1):] ^ eos).astype(np.int32))
        return g.start(g.table_rows(hist))

    def __call__(self, hidden, ids, cache=None, mask=None, started=None):
        if mask is not None:
            raise NotImplementedError("padded batches are not supported by the disk n-gram reader")
        emb = self.ngram.finish(started if started is not None else self.start(ids, cache)).astype(hidden.dtype)
        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(*key.shape[:-1], self.hc, self.d)
        value = self.value_proj(emb)
        query = self.norm_query(hidden).reshape(*hidden.shape[:-1], self.hc, self.d)
        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(*hidden.shape[:-1], -1)
        return gated + self._short_conv(self.norm_conv(gated), cache)

    def _short_conv(self, x, cache):
        n = self.short_conv_state_len
        state = (cache[2] if (cache is not None and cache[2] is not None)
                 else mx.zeros((x.shape[0], n, x.shape[-1]), dtype=x.dtype))
        full = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[2] = _keep_last(full, n, cache.lengths)
            if _EVAL_CONV and x.shape[1] > 1:  # M1, as the DeltaNet conv state
                mx.eval(cache[2])
        return nn.silu(self.conv1d(full))


class GatedResidual(nn.Module):
    """Hyper-connection read: gated mean of the hc normed streams; with combine, also the per-stream inject."""

    def __init__(self, a: TextArgs, use_combine=True):
        super().__init__()
        self.hc, self.d, self.lowrank, self.use_combine = a.hc_count, a.hidden_size, a.hc_lowrank, use_combine
        hc_dim = self.hc * self.d
        self.hc_norm = RMSNorm(hc_dim, group_size=self.d, eps=a.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_dim, self.lowrank + (self.hc if use_combine else 0), bias=False)
        self.input_mix_weight_up = nn.Linear(self.lowrank, hc_dim, bias=False)

    def per_stream(self, hyper):
        """[..., hc, d]: each stream's share of the mixed input (their sum is what __call__ returns as `mixed`):
        the router is linear, so router(share s) are the per-stream logits (C2 traces, idea 4a)."""
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w = mx.sigmoid(self.input_mix_weight_up(nn.silu(down[..., :self.lowrank] / self.hc)))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        return w * normed.reshape(*normed.shape[:-1], self.hc, self.d) / self.hc

    def __call__(self, hyper):
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w = mx.sigmoid(self.input_mix_weight_up(nn.silu(down[..., :self.lowrank] / self.hc)))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
        if not self.use_combine:
            return mixed
        return mixed, 2 * mx.sigmoid(down[..., self.lowrank:] / self.hc)


def _inject(hyper, x, inject):
    """Add x to every hyper-connection stream, scaled per stream."""
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


class DecoderLayer(nn.Module):
    def __init__(self, a: TextArgs, layer_idx):
        super().__init__()
        self.layer_type = a.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(a)
        else:
            self.self_attn = Attention(a)
        self.mlp = SparseMoeBlock(a)
        if layer_idx + 1 in a.ple_layer_ids:  # counted from 1
            self.ple = PLELayer(a, a.ple_layer_ids.index(layer_idx + 1))
        else:
            self.ple = None
        self.attn_hyper_connection = GatedResidual(a)
        self.mlp_hyper_connection = GatedResidual(a)

    def __call__(self, h, mask, conv_mask, cache, ids, started=None):
        if self.ple is not None:
            h = h + self.ple(h.astype(mx.bfloat16) if FP32_STREAM else h, ids, cache, mask=conv_mask, started=started)
        x, inject = self.attn_hyper_connection(h)
        if FP32_STREAM:
            x = x.astype(mx.bfloat16)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, conv_mask, cache)
        else:
            x = self.self_attn(x, mask, cache)
        h = _inject(h, x, inject)
        x, inject = self.mlp_hyper_connection(h)
        if FP32_STREAM:
            x = x.astype(mx.bfloat16)
        object.__setattr__(self.mlp, "_streams", h)  # A4: MacEngine guesses the next layers' experts from the streams
        object.__setattr__(self.mlp, "_inj", inject)  # C6: how this layer's MoE output enters the streams
        return _inject(h, self.mlp(x), inject)


class Qwen4Model(nn.Module):
    def __init__(self, a: TextArgs):
        super().__init__()
        self.hc = a.hc_count
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [DecoderLayer(a, i) for i in range(a.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(a, use_combine=False)  # no final norm: the mixer normalizes
        self.first_attention = a.layer_types.index("full_attention")
        self.first_linear = a.layer_types.index("linear_attention")

    def __call__(self, ids, cache=None):
        h = self.embed_tokens(ids)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[self.first_attention])
        conv_mask = create_ssm_mask(h, cache[self.first_linear])
        h = mx.tile(h, (1, 1, self.hc))
        if FP32_STREAM:
            h = h.astype(mx.float32)
        # the PLE layers' n-gram rows depend on the ids only: their reads (~1 ms, cold rows) start now and run while
        # the layers below are built and computed (the PLE layer is layer 1: under layer 0's router sync and reads)
        started = [layer.ple.start(ids, c) if layer.ple is not None and conv_mask is None else None
                   for layer, c in zip(self.layers, cache)]
        for layer, c, st in zip(self.layers, cache, started):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids, started=st)
        return self.hyper_connection_mixer(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4Model(args.text)
        self.lm_head = nn.Linear(args.text.hidden_size, args.text.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        return self.lm_head(self.model(inputs, cache))

    def sanitize(self, weights):
        """The checkpoint is in mlx-lm's layout already. Dropped: the n-gram tables (read from disk), MTP and vision
        weights (none in the text checkpoint)."""
        out = {}
        for k, v in weights.items():
            if ".ngram_embedding." in k or k.startswith(("mtp.", "model.mtp.", "visual.")):
                continue
            if "block_inject" in k or k.startswith(("model.language_model.", "language_model.")):
                raise ValueError(f"{k}: not an mlx-lm qwen4 checkpoint (convert it with mlx-lm first)")
            out[k] = v
        return out

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        # attention: keys and values; deltanet: conv + recurrent state; the PLE layer adds its conv state and history
        return [AttnCache(KVCache(), KVCache()) if l.layer_type == "full_attention" else ArraysCache(2 if l.ple is None else 4)
                for l in self.layers]


def get_classes(config):
    return Model, ModelArgs


def load(path, ngram_gguf=None, weights=True, meta_gguf=None, mlx_ngram=False):
    """-> (model, config): non-expert weights loaded lazily (the experts stay unevaluated until MacEngine drops them),
    the n-gram readers attached. ngram_gguf: the n-gram rows from that GGUF (DASLab's n-gram file, Q8_0), not from the
    MLX checkpoint; meta_gguf: the main GGUF, whose metadata holds the table's head offsets (gguf_dense.GGUFNGram).
    weights=False: the skeleton only, from config.json (every parameter lazily random, in the checkpoint's bf16, until
    gguf_dense.load_dense replaces it: nothing may evaluate the parameters before; the directory then needs no
    safetensors, and the n-gram rows must come from ngram_gguf)."""
    from mlx_lm.utils import load_model
    path = Path(path)
    if weights:
        model, config = load_model(path, lazy=True, strict=False, get_model_classes=get_classes)
    else:
        if not ngram_gguf and not mlx_ngram:  # mlx_ngram: the skeleton check, the MLX files still there
            raise ValueError(f"{path}: no safetensors, so no n-gram tables: ngram_gguf is needed")
        from mlx_lm.utils import load_config
        config = load_config(path)
        model_class, args_class = get_classes(config)
        model = model_class(args_class.from_dict(config))
        # as load_model: eval mode. No quantized modules (load_dense builds its own from the GGUF); the dtype is the
        # checkpoint's (every float tensor is bf16 there): load_dense gives the router, the norms and the convolutions
        # the dtype of what they replace (a float32 skeleton would silently keep the folded norms F32)
        model.set_dtype(mx.bfloat16)
        model.eval()
    q = config.get("quantization") or {}
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            if ngram_gguf:
                from pockettitan.gguf_dense import GGUFNGram  # here: gguf_dense imports this module
                layer.ple.ngram = GGUFNGram(ngram_gguf, model.args.text, layer.ple.ple_index, meta_gguf=meta_gguf)
            else:
                layer.ple.ngram = NGramReader(path, model.args.text, i, layer.ple.ple_index, q)
    return model, config


def close(model):
    for layer in model.layers:
        if layer.ple is not None and layer.ple.ngram is not None:
            layer.ple.ngram.close()
