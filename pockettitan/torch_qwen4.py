"""Qwen4-MoE (35B-A3B, text only) reference forward in PyTorch on the unmodified MLX 4-bit checkpoint.

Subclass of torch_next.Qwen3NextMoE (same Gated DeltaNet recurrence, gated attention, experts, shared expert). New:
- hyper-connections: the residual is hc_count streams of D (one vector [hc * D]). Each block (attention, MoE)
  reads a gated mean of the normed streams (hc_mix) and adds its output to every stream with a per-stream weight
  (hc_inject). There is no input_layernorm / post_attention_layernorm / model.norm: the last hc_mix gives the
  hidden state for lm_head;
- PLE, before layer ple_layer_ids[0] (counted from 1): hashed 2-gram and 3-gram embeddings (NGram: rows are read
  from disk, the 11.5 GB table is never loaded), gated per stream, plus a dilated depthwise conv over past tokens;
- QSA indexer on the full-attention layers: attention only sees the `indexer_budget // r` best complete blocks of
  r = indexer_compress_ratio tokens, plus the unfinished block. A query at position p (from 0) is affected only if
  (p + 1) // r > budget // r, i.e. p >= budget + r - 1 (2051 for the real model); below that it is a no-op;
- linear attention: separate in_proj_qkv / z / b / a (plain order), output gate sigmoid(z) (output_gate_type).

Tensor layout relied on (mlx-lm PR 2140, models/qwen4_exp/checkpoint.py; tests/test_qwen4_equivalence.py;
`python -m pockettitan.torch_qwen4 <model_dir>` checks a real checkpoint, reading only headers and small tensors):
- hc_norm, norm_key/query/conv, q_norm, k_norm, q_layernorm, k_layernorm stored as 1 + w_hf; linear_attn.norm as is;
- *_hyper_connection.input_mix_weight_down = [hc_lowrank rows of HF's, then HF's block_inject_weight (hc rows)];
- ngram_embedding.{h}: one table per hash head (HF: one padded table / equal row shards);
- conv1d [C, K, 1]; experts as switch_mlp [E, out, in]; mlp.gate unquantized (Qwen4) or quantized (make_gate).
Qwen3.8-Flash-Next (model_type qwen4_exp, same text architecture) is read after pockettitan/convert_qwen4_exp.py.

Residual interface for per-layer scripts (analysis/miss_policy.py's x = h + y cannot hold; attn, linear_attn,
route, expert, qparams, files, layers[i]["sgate"/"sg"/"su"/"sd"], logits are as in Qwen3NextMoE):
    H = m.start(ids)
    for i in range(m.L):
        H = m.attn_block(i, H, ids, pos)       # PLE + attention
        x, inj = m.mlp_in(i, H)                # MoE input [B, T, D], stream weights [B, T, hc]
        H = hc_inject(H, y, inj)               # y = MoE output [B, T, D] in BF
    h = m.final(H)
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import pockettitan.torch_next as tn  # tn.BF is the activation dtype (the tests switch it)
from pockettitan.st_reader import SafetensorsReader, st_open
from pockettitan.tiers import BlobFile
from pockettitan.torch_model import dequant
from pockettitan.model_config import flatten_config
from pockettitan.torch_next import QLinear, Qwen3NextMoE

FULL = ("full_attention", "indexed_attention")


def check_config(c):
    ids = c.get("ple_layer_ids") or []
    if len(ids) != 1 or c["layer_types"][ids[0] - 1] in FULL:
        raise NotImplementedError(f"exactly one PLE layer, on a linear-attention layer, is supported: {ids}")
    if c.get("hidden_act", "silu") != "silu" or c.get("output_gate_type") not in (None, "silu", "sigmoid"):
        raise NotImplementedError("hidden_act must be silu, output_gate_type silu or sigmoid")
    if c.get("indexer_kv_heads") != 1 or c.get("tie_word_embeddings") or c.get("attention_bias"):
        raise NotImplementedError("needs indexer_kv_heads = 1, untied embeddings, no attention bias")


# -------------------------------------------------------------------- maths shared with fast_qwen4.py (any leading dims)
def hc_mix(H, G, lr, eps):
    """H [..., hc * D] -> block input [..., D], stream weights [..., hc] (None for the final mixer).
    G: n = folded norm weight [hc, D], down / up = callables (quantized matvecs)."""
    hc = G["n"].shape[0]
    n = tn.rms_norm(H.unflatten(-1, (hc, -1)), G["n"], eps)
    d = G["down"](n.flatten(-2))
    w = torch.sigmoid(G["up"](F.silu(d[..., :lr] / hc)))
    x = (w.unflatten(-1, (hc, -1)) * n).float().mean(-2).to(tn.BF)
    return x, (2 * torch.sigmoid(d[..., lr:] / hc) if d.shape[-1] > lr else None)


def hc_inject(H, y, inj):
    """Add y [..., D] to every stream of H [..., hc * D], scaled by inj [..., hc]."""
    return H + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


def ple_gate(H, emb, P, eps):
    """n-gram embedding emb [..., De], streams H -> gated value [..., hc * D] and its norm (the conv input)."""
    hc, D = P["nk"].shape
    key = tn.rms_norm(P["key"](emb).unflatten(-1, (hc, D)), P["nk"], eps).float()
    query = tn.rms_norm(H.unflatten(-1, (hc, D)), P["nq"], eps).float()
    g = (key * query).sum(-1, keepdim=True) / math.sqrt(D)
    g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
    v = (torch.sigmoid(g) * P["value"](emb).float().unsqueeze(-2)).to(tn.BF)
    return v.flatten(-2), tn.rms_norm(v, P["nc"], eps).flatten(-2)


def silu_conv(xin, w, dil):
    """silu of a causal dilated depthwise conv. xin [..., (K-1) * dil + T, C], w [C, K] -> [..., T, C]."""
    K = w.shape[1]
    T = xin.shape[-2] - (K - 1) * dil
    xf = xin.float()
    return F.silu(sum(xf.narrow(-2, j * dil, T) * w[:, j] for j in range(K))).to(tn.BF)


def qsa_blocks(scores, n_complete, k):
    """Blocks attended to: top k of the complete ones. scores [..., nb], n_complete [..., 1] -> bool [..., nb]."""
    nb = scores.shape[-1]
    s = scores.masked_fill(torch.arange(nb, device=scores.device) >= n_complete, float("-inf"))
    v, idx = s.topk(min(k, nb), dim=-1)
    return torch.zeros_like(s, dtype=torch.bool).scatter(-1, idx, v > float("-inf"))


# -------------------------------------------------------------------------------------------------- n-gram table
_M64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(v):
    v = (v + _GAMMA) & _M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _M64
    return v ^ (v >> 31)


def _primes_from(start, count):
    out, p = [], start
    while len(out) < count:
        if p > 1 and all(p % d for d in range(2, math.isqrt(p) + 1)):
            out.append(p)
        p += 1
    return out


class NGram:
    """Hashed n-gram embedding, rows read from the safetensors files on demand: per token, (ngram_size - 1) *
    heads_per_ngram rows, 3 small reads each (codes, scales, biases). Nothing is kept in memory."""

    def __init__(self, path, c, threads=16):
        self.n, self.eos, self.hp = c["ngram_size"], c["ngram_eos"], c["heads_per_ngram"]
        self.heads = (self.n - 1) * self.hp
        self.dim = c["ple_embed_dim"] // self.heads
        self.sizes = _primes_from(c["ngram_vocab_size_base"], self.heads)
        half = max(1, ((1 << 63) - 1) // c["vocab_size"] // 2)
        seed = c.get("seed", 1234)
        self.mult = [2 * (_splitmix64((seed + _GAMMA * (s + 1)) & _M64) % half) + 1 for s in range(self.n)]
        where, q = SafetensorsReader(path).where, c["quantization"]
        base = f"model.layers.{c['ple_layer_ids'][0] - 1}.ple.ple_embedding.ngram_embedding."
        self.files, self.loc = {}, []
        for h, size in enumerate(self.sizes):
            o = q.get(f"{base}{h}", {})
            qp = (o.get("bits", q["bits"]), o.get("group_size", q["group_size"]))
            if h and qp != (self.bits, self.gs):
                raise ValueError("n-gram tables with different quantization are not supported")
            self.bits, self.gs = qp
            want = dict(weight=("U32", self.dim * self.bits // 32), scales=("BF16", self.dim // self.gs),
                        biases=("BF16", self.dim // self.gs))
            row = {}
            for x, (dt, cols) in want.items():
                fn, off, _, d, shape = where.get(f"{base}{h}.{x}", (None, 0, 0, "missing", []))
                if d != dt or list(shape) != [size, cols]:
                    raise ValueError(f"{base}{h}.{x}: expected {dt} {[size, cols]} (one table per hash head, as "
                                     f"mlx-lm writes), found {d} {list(shape)}")
                if fn not in self.files:
                    self.files[fn] = BlobFile(fn, direct=False, threads=threads)
                row[x] = (self.files[fn], off)
            self.loc.append(row)

    def ids(self, hist):
        """hist [B, n - 1 + T] (the n - 1 tokens before, EOS at the start) -> table rows [B, T, heads]."""
        hist, n = hist.long().cpu(), self.n
        T = hist.shape[1] - (n - 1)
        prev, mixed, out = None, None, []
        for s in range(n):
            t = hist[:, n - 1 - s: n - 1 - s + T]
            if s >= 2:  # nothing is read past an EOS
                t = torch.where(prev == self.eos, self.eos, t)
            prev = t
            mixed = t * self.mult[s] if s == 0 else mixed ^ (t * self.mult[s])
            if s:
                sizes = torch.tensor(self.sizes[(s - 1) * self.hp: s * self.hp])
                out.append(mixed[..., None] % sizes)
        return torch.cat(out, -1)

    def rows(self, ids):
        """ids [..., heads] -> concatenated embeddings [..., heads * dim] (BF, CPU)."""
        out = [self._rows(x) for x in ids.reshape(-1, self.heads).split(256)]
        return torch.cat(out).view(*ids.shape[:-1], -1)

    def _rows(self, ids):
        N = ids.shape[0]
        t = dict(weight=torch.empty(N, self.heads, self.dim * self.bits // 32, dtype=torch.int32),
                 scales=torch.empty(N, self.heads, self.dim // self.gs, dtype=torch.bfloat16))
        t["biases"] = torch.empty_like(t["scales"])
        futs = []
        for x, buf in t.items():
            nb, p = buf.shape[2] * buf.element_size(), buf.data_ptr()
            for j, r in enumerate(ids.flatten().tolist()):
                f, off = self.loc[j % self.heads][x]
                futs.append(f.submit(p + j * nb, nb, off + r * nb, urgent=True))
        errs = [f.exception() for f in futs]  # wait for all of them before the buffers can go away
        for e in errs:
            if e is not None:
                raise e
        return dequant(t["weight"], t["scales"], t["biases"], self.bits, self.gs).view(N, -1).to(tn.BF)

    def close(self):
        for f in self.files.values():
            f.close()


class DenseGate:
    """Unquantized router: fp32 logits (as MLX)."""

    def __init__(self, w):
        self.w = w

    def mv(self, x):
        return x.float() @ self.w.float().T

    __call__ = mv


class QuantGate:
    """Quantized router (e.g. 8-bit in Qwen3.8-Flash-Next's MLX file): dequantized to fp32 at each call (5 MB at
    most, so it is never kept dequantized), fp32 logits like DenseGate."""

    def __init__(self, w, s, b, bits, gs):
        self.w, self.s, self.b, self.bits, self.gs = w, s, b, bits, gs

    def mv(self, x):
        return x.float() @ tn.dequant(self.w, self.s, self.b, self.bits, self.gs).T

    __call__ = mv


def make_gate(get, name, q, device):
    """Router `name` (without .weight): DenseGate for an unquantized one, QuantGate for an MLX-quantized one.
    get: tensor name -> tensor (raises KeyError if absent); q: the config's quantization dict."""
    w = get(name + ".weight")
    try:
        s, b = get(name + ".scales"), get(name + ".biases")
    except KeyError:
        return DenseGate(w.to(device))
    o = q.get(name, {})
    bits, gs = o.get("bits", q["bits"]), o.get("group_size", q["group_size"])
    if w.dtype not in (torch.int32, torch.uint32) or w.shape[-1] * 32 // bits != s.shape[-1] * gs:
        raise ValueError(f"{name}: shapes {list(w.shape)} / {list(s.shape)} do not match {bits} bits, group {gs}")
    return QuantGate(w.view(torch.int32).to(device), s.to(device), b.to(device), bits, gs)


def conv_weight(w):
    """MLX [C, K, 1] (or HF [C, 1, K]) -> [C, K] fp32."""
    return (w[..., 0] if w.shape[-1] == 1 else w[:, 0, :]).float()


# ---------------------------------------------------------------------------------------------------------- model
class Qwen4MoE(Qwen3NextMoE):
    def __init__(self, path, device="cpu"):
        self.path, self.dev = Path(path), device
        self.cfg = c = flatten_config(json.load(open(self.path / "config.json")))
        check_config(c)
        self.q = c["quantization"]
        self.L, self.E, self.k = c["num_hidden_layers"], c["num_experts"], c["num_experts_per_tok"]
        self.norm_topk = c.get("norm_topk_prob", True)
        self.D, self.eps, self.hc, self.lr = c["hidden_size"], c["rms_norm_eps"], c["hc_count"], c["hc_lowrank"]
        self.H, self.KV, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.rd = int(self.hd * c["partial_rotary_factor"])
        self.Hk, self.Hv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.Dk, self.Dv, self.Kc = c["linear_key_head_dim"], c["linear_value_head_dim"], c["linear_conv_kernel_dim"]
        self.key_dim, self.value_dim = self.Hk * self.Dk, self.Hv * self.Dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.gate_act = torch.sigmoid if c.get("output_gate_type") == "sigmoid" else F.silu
        self.ih, self.ihd, self.ir = c["indexer_n_heads"], c["indexer_head_dim"], c["indexer_compress_ratio"]
        self.iblocks = c["indexer_budget"] // self.ir
        self.full = [t in FULL for t in c["layer_types"]]
        self.ple_at, self.dil = c["ple_layer_ids"][0] - 1, c["ngram_size"]
        self.ple_len = (c["ple_conv_kernel_size"] - 1) * self.dil
        self.ngram = NGram(self.path, c)

        self.files, res = {}, {}
        for fn in sorted(self.path.glob("*.safetensors")):
            f = st_open(str(fn))
            for k in f.keys():
                self.files[k] = f
                if ".switch_mlp." not in k and ".ngram_embedding." not in k:
                    res[k] = f.get_tensor(k)
        ql = lambda n: QLinear(res, n, *self.qparams(n), device)
        dv = lambda n: res[n].to(device)
        self.embed, self.head = ql("model.embed_tokens"), ql("lm_head")
        def hcon(n):
            rows = res[n + "input_mix_weight_down.scales"].shape[0]
            want = self.lr + (0 if "hyper_connection_mixer" in n else self.hc)
            if rows != want:  # block_inject rows missing or extra (see pockettitan/convert_qwen4_exp.py)
                raise ValueError(f"{n}input_mix_weight_down: {rows} rows, expected {want}")
            return dict(n=dv(n + "hc_norm.weight").view(self.hc, self.D), down=ql(n + "input_mix_weight_down"),
                        up=ql(n + "input_mix_weight_up"))
        self.mixer = hcon("model.hyper_connection_mixer.")
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            P = dict(full=self.full[i], hca=hcon(p + "attn_hyper_connection."), hcm=hcon(p + "mlp_hyper_connection."),
                     gate=make_gate(lambda n: res[n], p + "mlp.gate", self.q, device), sgate=ql(p + "mlp.shared_expert_gate"),
                     sg=ql(p + "mlp.shared_expert.gate_proj"), su=ql(p + "mlp.shared_expert.up_proj"),
                     sd=ql(p + "mlp.shared_expert.down_proj"))
            if P["full"]:
                a = p + "self_attn."
                P.update(q=ql(a + "q_proj"), k=ql(a + "k_proj"), v=ql(a + "v_proj"), o=ql(a + "o_proj"),
                         qn=dv(a + "q_norm.weight"), kn=dv(a + "k_norm.weight"), iqk=ql(a + "indexer.index_qk_proj"),
                         iqn=dv(a + "indexer.q_layernorm.weight"), ikn=dv(a + "indexer.k_layernorm.weight"))
            else:
                a = p + "linear_attn."
                P.update(qkv=ql(a + "in_proj_qkv"), z=ql(a + "in_proj_z"), b=ql(a + "in_proj_b"), a=ql(a + "in_proj_a"),
                         out=ql(a + "out_proj"), conv=conv_weight(dv(a + "conv1d.weight")),
                         A=-dv(a + "A_log").float().exp(), dt=dv(a + "dt_bias").float(), gn=dv(a + "norm.weight"))
            if i == self.ple_at:
                a = p + "ple."
                nw = lambda n: dv(a + n + ".weight").view(self.hc, self.D)
                P["ple"] = dict(key=ql(a + "key_proj"), value=ql(a + "value_proj"), nk=nw("norm_key"), nq=nw("norm_query"),
                                nc=nw("norm_conv"), conv=conv_weight(dv(a + "conv1d.weight")))
            self.layers.append(P)
        self.inv_freq = (c["rope_theta"] ** (-torch.arange(0, self.rd, 2, dtype=torch.float32) / self.rd)).to(device)

    def is_full(self, i):
        return self.full[i]

    # ---------------- state ----------------
    def new_state(self, B=1):
        st = super().new_state(B)
        for i, S in enumerate(st["layers"]):
            if self.full[i]:
                S["ik"] = None
        S = st["layers"][self.ple_at]
        S["ng"] = torch.full((B, self.ngram.n - 1), self.ngram.eos, dtype=torch.long)
        S["pconv"] = torch.zeros(B, self.ple_len, self.hc * self.D, dtype=tn.BF, device=self.dev)
        return st

    # ---------------- PLE ----------------
    def ple(self, i, H, ids, S):
        """The n-gram term added to the streams before layer i. S as in new_state (None: start of the sequence)."""
        P, B, ids = self.layers[i]["ple"], H.shape[0], ids.cpu().long()
        if S is None:
            S = dict(ng=torch.full((B, self.ngram.n - 1), self.ngram.eos, dtype=torch.long),
                     pconv=torch.zeros(B, self.ple_len, H.shape[-1], dtype=H.dtype, device=H.device))
        hist = torch.cat([S["ng"], ids], 1)
        emb = self.ngram.rows(self.ngram.ids(hist)).to(H.device)
        v, vn = ple_gate(H, emb, P, self.eps)
        xin = torch.cat([S["pconv"], vn], 1)
        S["ng"], S["pconv"] = hist[:, -(self.ngram.n - 1):], xin[:, -self.ple_len:].clone()
        return v + silu_conv(xin, P["conv"], self.dil)

    # ---------------- full attention with the QSA indexer ----------------
    def qsa_mask(self, P, x, pos, S):
        """Attention mask [B, 1, T, Sl] of the QSA selection, or None where it would be the causal mask."""
        B, T, _ = x.shape
        q, k = P["iqk"](x).split([self.ih * self.ihd, self.ihd], -1)
        if S is not None:
            S["ik"] = k = k if S["ik"] is None else torch.cat([S["ik"], k], 1)
        Sl, r = k.shape[1], self.ir
        nb = Sl // r
        if nb <= self.iblocks:
            return None
        kb = k[:, :nb * r].view(B, nb, r, -1).float().mean(2).to(tn.BF)
        kb = self.rope(tn.rms_norm(kb, P["ikn"], self.eps), torch.arange(nb, device=x.device) * r)
        q = self.rope(tn.rms_norm(q.view(B, T, self.ih, -1).transpose(1, 2), P["iqn"], self.eps), pos)
        scores = (q.float() @ kb.float().transpose(1, 2)[:, None]).relu().sum(1) / math.sqrt(self.ihd)  # [B, T, nb]
        done = ((pos + 1) // r)[:, None]
        m = F.pad(qsa_blocks(scores, done, self.iblocks).repeat_interleave(r, -1), (0, Sl - nb * r))
        col = torch.arange(Sl, device=x.device)
        return (m | ((col >= done * r) & (col <= pos[:, None])))[:, None]

    def attn(self, i, x, pos, S):
        """x [B, T, D] -> [B, T, D]; S: dict(k, v, ik) updated in place (None: whole sequence)."""
        P = self.layers[i]
        B, T, _ = x.shape
        qg = P["q"](x).view(B, T, self.H, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:].reshape(B, T, -1)
        q = tn.rms_norm(q, P["qn"], self.eps).transpose(1, 2)
        k = tn.rms_norm(P["k"](x).view(B, T, self.KV, self.hd), P["kn"], self.eps).transpose(1, 2)
        v = P["v"](x).view(B, T, self.KV, self.hd).transpose(1, 2)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if S is not None:
            if S["k"] is not None:
                k, v = torch.cat([S["k"], k], 2), torch.cat([S["v"], v], 2)
            S["k"], S["v"] = k, v
        m, Sl = self.qsa_mask(P, x, pos, S), k.shape[2]
        if m is None:
            m = torch.ones(T, Sl, dtype=torch.bool, device=x.device).tril(Sl - T)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True).transpose(1, 2).reshape(B, T, -1)
        return P["o"]((o.float() * torch.sigmoid(gate.float())).to(tn.BF))

    # ---------------- Gated DeltaNet ----------------
    def linear_attn(self, i, x, S):
        """x [B, T, D]; S: dict(conv, rec) updated in place (None = zero initial state, discarded)."""
        P, BF = self.layers[i], tn.BF
        B, T, _ = x.shape
        mixed = P["qkv"](x)
        prev = S["conv"] if S is not None else torch.zeros(B, self.Kc - 1, self.conv_dim, dtype=BF, device=self.dev)
        xin = torch.cat([prev, mixed], 1)
        if S is not None:
            S["conv"] = xin[:, -(self.Kc - 1):].clone()
        co = silu_conv(xin, P["conv"], 1).float()
        q, k, v = torch.split(co, [self.key_dim, self.key_dim, self.value_dim], -1)
        r = self.Hv // self.Hk
        q = q.view(B, T, self.Hk, self.Dk).repeat_interleave(r, 2)
        k = k.view(B, T, self.Hk, self.Dk).repeat_interleave(r, 2)
        v = v.view(B, T, self.Hv, self.Dv)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * self.Dk ** -0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(P["b"](x).float())
        g = (P["A"] * F.softplus(P["a"](x).float() + P["dt"])).exp()
        st = S["rec"] if S is not None else torch.zeros(B, self.Hv, self.Dk, self.Dv, device=self.dev)
        out = torch.empty(B, T, self.Hv, self.Dv, device=self.dev)
        for t in range(T):
            st = st * g[:, t, :, None, None]
            kt = k[:, t]
            delta = (v[:, t] - torch.einsum("bhkv,bhk->bhv", st, kt)) * beta[:, t, :, None]
            st = st + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            out[:, t] = torch.einsum("bhkv,bhk->bhv", st, q[:, t])
        if S is not None:
            S["rec"] = st
        z = P["z"](x).view(B, T, self.Hv, self.Dv)
        o = (tn.rms_norm(out.to(BF), P["gn"], self.eps).float() * self.gate_act(z.float())).to(BF)
        return P["out"](o.reshape(B, T, -1))

    # ---------------- residual interface and forward ----------------
    def start(self, ids):
        return self.embed.rows(ids.to(self.dev)).repeat(1, 1, self.hc)

    def attn_block(self, i, H, ids, pos, S=None):
        """Streams after the PLE term and the attention of layer i."""
        if i == self.ple_at:
            H = H + self.ple(i, H, ids, S)
        x, inj = hc_mix(H, self.layers[i]["hca"], self.lr, self.eps)
        return hc_inject(H, self.attn(i, x, pos, S) if self.full[i] else self.linear_attn(i, x, S), inj)

    def mlp_in(self, i, H):
        return hc_mix(H, self.layers[i]["hcm"], self.lr, self.eps)

    def final(self, H):
        return hc_mix(H, self.mixer, self.lr, self.eps)[0]

    @torch.no_grad()
    def forward(self, ids, state=None, log=None):
        B, T = ids.shape
        p0 = state["pos"] if state is not None else 0
        pos = torch.arange(p0, p0 + T, device=self.dev)
        H = self.start(ids)
        for i in range(self.L):
            H = self.attn_block(i, H, ids, pos, state["layers"][i] if state is not None else None)
            x, inj = self.mlp_in(i, H)
            H = hc_inject(H, self.moe(i, x.reshape(B * T, -1)).view(B, T, -1), inj)
            if log:
                log(i)
        if state is not None:
            state["pos"] = p0 + T
        return self.final(H)

    def close(self):
        self.ngram.close()


# ------------------------------------------------------------------------------------------ checkpoint sanity check
def check_checkpoint(path):
    """Verify the layout assumptions of this file on a real checkpoint: headers and a few MB of small tensors."""
    c = flatten_config(json.load(open(Path(path) / "config.json")))
    rd, bad = SafetensorsReader(path), []
    D, hc, lr, I, E = c["hidden_size"], c["hc_count"], c["hc_lowrank"], c["moe_intermediate_size"], c["num_experts"]
    kd, vd = c["linear_num_key_heads"] * c["linear_key_head_dim"], c["linear_num_value_heads"] * c["linear_value_head_dim"]
    q, norms = c["quantization"], {}

    def ok(cond, msg):
        if not cond:
            bad.append(msg)

    def shape(name, want, dtypes=("BF16", "F16", "F32")):
        w = rd.where.get(name)
        good = w is not None and list(w[4]) == list(want) and w[3] in dtypes
        ok(good, f"{name}: expected {list(want)}, found {w and (w[3], w[4])}")
        return good

    def quant(name, out, inn, lead=()):
        bits = q.get(name, {}).get("bits", q["bits"])
        gs = q.get(name, {}).get("group_size", q["group_size"])
        ok(gs in (32, 64), f"{name}: group size {gs}")
        ok(".switch_mlp." not in name or bits == 4, f"{name}: {bits} bits")
        shape(f"{name}.weight", [*lead, out, inn * bits // 32], ("U32",))
        for x in ("scales", "biases"):
            shape(f"{name}.{x}", [*lead, out, inn // gs], ("BF16",))

    def norm(name, n):
        if shape(name, [n]):
            norms.setdefault(name.split(".")[-2], []).append(rd.get(name).float().mean().item())

    try:
        check_config(c)
        NGram(path, c).close()
    except (ValueError, NotImplementedError) as e:
        bad.append(str(e))
    for n in ("model.embed_tokens", "lm_head"):
        quant(n, c["vocab_size"], D)
    hcs = [("model.hyper_connection_mixer.", lr)]
    for i, t in enumerate(c["layer_types"]):
        p = f"model.layers.{i}."
        hcs += [(p + "attn_hyper_connection.", lr + hc), (p + "mlp_hyper_connection.", lr + hc)]
        if p + "mlp.gate.scales" in rd.where:  # quantized router (Qwen3.8-Flash-Next)
            quant(p + "mlp.gate", E, D)
        else:
            shape(p + "mlp.gate.weight", [E, D])
        for x, o, n in (("gate_proj", I, D), ("up_proj", I, D), ("down_proj", D, I)):
            quant(p + "mlp.switch_mlp." + x, o, n, (E,))
        if t in FULL:
            hd, a = c["head_dim"], p + "self_attn."
            quant(a + "q_proj", c["num_attention_heads"] * hd * 2, D)
            quant(a + "k_proj", c["num_key_value_heads"] * hd, D)
            quant(a + "indexer.index_qk_proj", (c["indexer_n_heads"] + 1) * c["indexer_head_dim"], D)
            norm(a + "q_norm.weight", hd)
            norm(a + "k_norm.weight", hd)
            for x in ("q_layernorm", "k_layernorm"):
                norm(f"{a}indexer.{x}.weight", c["indexer_head_dim"])
        else:
            a = p + "linear_attn."
            quant(a + "in_proj_qkv", 2 * kd + vd, D)
            quant(a + "in_proj_z", vd, D)
            shape(a + "conv1d.weight", [2 * kd + vd, c["linear_conv_kernel_dim"], 1])
    for n, down in hcs:
        quant(n + "input_mix_weight_down", down, hc * D)
        quant(n + "input_mix_weight_up", hc * D, lr)
        norm(n + "hc_norm.weight", hc * D)
    p = f"model.layers.{c['ple_layer_ids'][0] - 1}.ple."
    quant(p + "key_proj", hc * D, c["ple_embed_dim"])
    shape(p + "conv1d.weight", [hc * D, c["ple_conv_kernel_size"], 1])
    for n in ("norm_key", "norm_query", "norm_conv"):
        norm(f"{p}{n}.weight", hc * D)
    for x, v in norms.items():  # one family at a time: a wrong one must not hide among the others
        med = sorted(v)[len(v) // 2]
        print(f"{x}: mean per tensor, median {med:.3f}, min {min(v):.3f}, max {max(v):.3f} "
              "(stored as 1 + w: expected around 1, not 0)")
        ok(med > 0.3, f"{x}: norm weights look like w, not 1 + w")
    for b in bad[:20]:
        print("  FAIL", b)
    print(f"{len(bad)} problem(s)" if bad else "checkpoint layout OK")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if check_checkpoint(sys.argv[1]) else 1)
