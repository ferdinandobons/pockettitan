"""Qwen3-MoE forward in PyTorch + CUDA on the unmodified MLX 4-bit checkpoint.

Port of what the MLX engine computes (mlx_lm qwen3_moe + pockettitan Engine static mode), so that
quality numbers measured on the PC are directly comparable with the Mac:
- weights are the same affine codes: w = s*q + b, group 64, codes packed little-end first in uint32;
- quantized matmuls: bf16 activations, weights dequantized in fp32, fp32 accumulation, bf16 output
  (what MLX quantized_matmul does);
- router: softmax in fp32 -> bf16, top-k, renormalized; expert outputs weighted and accumulated in fp32
  (Engine static path);
- truncated experts (bit planes): 2 bits q_hat = 4k + 1.5, 3 bits q_hat = 2m + 0.5 (midpoint rule, E20),
  folded into the bias exactly as Engine.msb_view does (bias b + s*beta in bf16).

Resident (attention, routers, norms, embeddings, head, ~0.9 GB) lives on the GPU in packed form.
Experts stay in CPU RAM / page cache (safetensors mmap) and are moved to the GPU one layer at a time.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from pockettitan.st_reader import st_open as safe_open  # plain reads: no Windows commit charge

BF = torch.bfloat16
MIDPOINT = {2: (0xC, 1.5), 1: (0xE, 0.5)}  # drop d bits: code mask, bias offset (in units of s)


def unpack(w, bits):
    """uint32 words (stored as int32) -> codes, little-end first. [..., n] -> [..., n*32/bits]."""
    sh = torch.arange(0, 32, bits, device=w.device, dtype=torch.int32)
    return ((w.unsqueeze(-1) >> sh) & (2 ** bits - 1)).reshape(*w.shape[:-1], -1)


def dequant(w, s, b, bits, gs, drop=0):
    """Affine dequantization to fp32 [..., out, in]. drop>0: keep only the top (4-drop) bits of a
    4-bit code and rebuild with the bucket midpoint (bias b + s*beta rounded in bf16, as in MLX)."""
    q = unpack(w, bits)
    if drop:
        mask, beta = MIDPOINT[drop]
        q = q & mask
        b = b + s * beta  # bf16 arithmetic, like Engine.msb_view
    q = q.float().reshape(*q.shape[:-1], -1, gs)
    return (q * s.float().unsqueeze(-1) + b.float().unsqueeze(-1)).reshape(*w.shape[:-1], -1)


def qmm(x, W):
    """bf16 x @ W.T with W fp32 (dequantized), fp32 accumulation, bf16 out."""
    return (x.float() @ W.T).to(BF)


def rms_norm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(BF)


class QLinear:
    def __init__(self, t, name, gs, bits, dev):
        self.w = t[f"{name}.weight"].view(torch.int32).to(dev)
        self.s, self.b = t[f"{name}.scales"].to(dev), t[f"{name}.biases"].to(dev)
        self.gs, self.bits = gs, bits

    def weight(self):
        return dequant(self.w, self.s, self.b, self.bits, self.gs)

    def __call__(self, x):
        return qmm(x, self.weight())

    def rows(self, ids):  # embedding lookup
        return dequant(self.w[ids], self.s[ids], self.b[ids], self.bits, self.gs).to(BF)


class Qwen3MoE:
    def __init__(self, path, device="cuda"):
        self.path, self.dev = Path(path), device
        self.cfg = c = json.load(open(self.path / "config.json"))
        self.q = c["quantization"]
        self.L, self.E, self.k = c["num_hidden_layers"], c["num_experts"], c["num_experts_per_tok"]
        self.H, self.KV = c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or c["hidden_size"] // self.H
        self.eps = c["rms_norm_eps"]
        self.files = {}
        res = {}
        for fn in sorted(self.path.glob("*.safetensors")):
            f = safe_open(str(fn), framework="pt", device="cpu")
            for k in f.keys():
                self.files[k] = f
                if ".switch_mlp." not in k:
                    res[k] = f.get_tensor(k)
        ql = lambda n: QLinear(res, n, *self.qparams(n), device)
        self.embed = ql("model.embed_tokens")
        self.head = ql("lm_head")
        self.norm = res["model.norm.weight"].to(device)
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            self.layers.append(dict(
                q=ql(p + "self_attn.q_proj"), k=ql(p + "self_attn.k_proj"), v=ql(p + "self_attn.v_proj"),
                o=ql(p + "self_attn.o_proj"), gate=ql(p + "mlp.gate"),
                qn=res[p + "self_attn.q_norm.weight"].to(device), kn=res[p + "self_attn.k_norm.weight"].to(device),
                ln1=res[p + "input_layernorm.weight"].to(device), ln2=res[p + "post_attention_layernorm.weight"].to(device)))
        inv = c["rope_theta"] ** (-torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd)
        self.inv_freq = inv.to(device)
        self.stats = dict(routed=0, low=0)

    def qparams(self, name):
        o = self.q.get(name, {})
        return o.get("group_size", self.q["group_size"]), o.get("bits", self.q["bits"])

    # ---------------- experts ----------------
    def layer_experts(self, i):
        """Packed expert tensors of layer i on the GPU: {proj: (w int32 [E,out,in/8], s, b)}."""
        out = {}
        for p in ("gate_proj", "up_proj", "down_proj"):
            n = f"model.layers.{i}.mlp.switch_mlp.{p}"
            t = [self.files[f"{n}.{x}"].get_tensor(f"{n}.{x}") for x in ("weight", "scales", "biases")]
            out[p] = (t[0].view(torch.int32).to(self.dev, non_blocking=True), t[1].to(self.dev), t[2].to(self.dev))
        out["_qp"] = self.qparams(f"model.layers.{i}.mlp.switch_mlp.gate_proj")
        return out

    @staticmethod
    def expert_weights(X, e, drop):
        gs, bits = X["_qp"]
        W = {p: dequant(X[p][0][e], X[p][1][e], X[p][2][e], bits, gs, drop) for p in ("gate_proj", "up_proj", "down_proj")}
        return W

    def ffn(self, x, W):
        g, u = qmm(x, W["gate_proj"]), qmm(x, W["up_proj"])
        return qmm(F.silu(g) * u, W["down_proj"])

    def route(self, i, x):
        """x [N, D] -> expert ids [N, k], normalized weights fp32 [N, k] (as the Engine sees them)."""
        g = torch.softmax(self.layers[i]["gate"](x).float(), dim=-1).to(BF)
        sc, inds = torch.topk(g, self.k, dim=-1)
        sc = (sc.float() / sc.float().sum(-1, keepdim=True)).to(BF).float()
        return inds, sc / sc.sum(-1, keepdim=True)

    def moe(self, i, x, tau=0.0, drop=2, X=None):
        """Static-mode MoE: expert uses with router weight < tau are computed from the top (4-drop) bits."""
        N, D = x.shape
        inds, sc = self.route(i, x)
        wts = sc.to(BF)
        low = sc < tau
        self.stats["routed"] += inds.numel()
        self.stats["low"] += int(low.sum())
        X = X or self.layer_experts(i)
        y = torch.zeros(N, D, dtype=torch.float32, device=self.dev)
        for e in torch.unique(inds).tolist():
            hit = inds == e
            for lowtier in (False, True):
                rows, slot = torch.nonzero(hit & (low if lowtier else ~low), as_tuple=True)
                if rows.numel() == 0:
                    continue
                W = self.expert_weights(X, e, drop if lowtier else 0)
                o = self.ffn(x[rows], W) * wts[rows, slot].unsqueeze(-1)
                y.index_add_(0, rows, o.float())
        return y.to(BF)

    # ---------------- attention ----------------
    def rope(self, x, pos):
        a = pos.float()[:, None] * self.inv_freq[None]
        cos, sin = a.cos(), a.sin()
        xf = x.float()
        x1, x2 = xf[..., : self.hd // 2], xf[..., self.hd // 2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(BF)

    def attn(self, i, x, pos, kv=None):
        """x [B, T, D]; kv: optional (k, v) cache tensors [B, KV, S, hd] to extend (decode)."""
        P = self.layers[i]
        B, T, _ = x.shape
        q = rms_norm(P["q"](x).view(B, T, self.H, self.hd), P["qn"], self.eps).transpose(1, 2)
        k = rms_norm(P["k"](x).view(B, T, self.KV, self.hd), P["kn"], self.eps).transpose(1, 2)
        v = P["v"](x).view(B, T, self.KV, self.hd).transpose(1, 2)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if kv is not None and kv[0] is not None:
            k, v = torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)
        causal = T > 1
        if causal and k.shape[2] != T:  # prefill on top of an existing cache
            S = k.shape[2]
            m = torch.ones(T, S, dtype=torch.bool, device=self.dev).tril(S - T)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True)
        else:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
        return P["o"](o.transpose(1, 2).reshape(B, T, -1)), (k, v)

    # ---------------- full forward (static, layer by layer) ----------------
    @torch.no_grad()
    def hidden(self, ids, tau=0.0, drop=2, log=None):
        """ids [B, T] -> final normed hidden states [B, T, D]. Every layer's experts are moved to the
        GPU once for the whole batch (one pass over the 16 GB of experts)."""
        B, T = ids.shape
        x = self.embed.rows(ids.to(self.dev))
        pos = torch.arange(T, device=self.dev)
        for i in range(self.L):
            P = self.layers[i]
            a, _ = self.attn(i, rms_norm(x, P["ln1"], self.eps), pos)
            h = x + a
            m = self.moe(i, rms_norm(h, P["ln2"], self.eps).reshape(B * T, -1), tau, drop)
            x = h + m.view(B, T, -1)
            if log:
                log(i)
        return rms_norm(x, self.norm, self.eps)

    def logits(self, h, block=16384):
        """LM head in vocabulary blocks (the full fp32 dequantized head would be 1.2 GB + temporaries)."""
        H, out = self.head, []
        for r in range(0, H.w.shape[0], block):
            W = dequant(H.w[r:r + block], H.s[r:r + block], H.b[r:r + block], H.bits, H.gs)
            out.append(qmm(h, W))
        return torch.cat(out, -1).float()
