"""Qwen3-Next (80B-A3B) reference forward in PyTorch on the unmodified MLX 4-bit checkpoint.

Correctness-first sibling of torch_model.py (Qwen3-MoE): same quantized-weight conventions (affine, group 64,
little-end-first uint32 codes, weights dequantized to fp32, fp32 accumulation, activations in BF), plus:

- hybrid layout: layer i is full (gated) attention if (i + 1) % full_attention_interval == 0, otherwise
  Gated DeltaNet linear attention (36 of 48 layers in the real model);
- every layer is MoE: 512 routed experts top-10 (softmax in fp32, top-k, renormalized: norm_topk_prob=True)
  plus one always-on shared expert scaled by sigmoid(shared_expert_gate(x));
- Gated DeltaNet in plain recurrent form, fp32 state and internals (HF's torch_recurrent_gated_delta_rule);
- one forward(ids, state) handles both the static case (state=None: whole sequence at once, zero initial
  state) and incremental decoding (state from new_state(), updated in place): per linear layer a conv state
  [B, K-1, conv_dim] (last K-1 inputs of the depthwise conv) and a recurrent state [B, Hv, Dk, Dv] fp32;
  per full-attention layer a KV cache [B, KV, S, head_dim].

MLX <-> HF layout differences (checked by tests/test_next_equivalence.py, see docs/QWEN3_NEXT.md):
- RMSNorm weights (input_layernorm, post_attention_layernorm, model.norm, self_attn.q_norm/k_norm) are stored
  by MLX as 1 + w_hf (HF computes x_hat * (1 + w)); linear_attn.norm (gated RMSNorm) is stored as is (HF and
  MLX both compute x_hat * w).
- linear_attn.conv1d.weight: MLX [C, K, 1] (channels-last Conv1d), HF [C, 1, K].
- routed experts: MLX switch_mlp.{gate,up,down}_proj stacked [E, out, in] (quantized per expert); HF 5.x
  experts.gate_up_proj [E, 2I, D] (gate rows then up rows) and experts.down_proj [E, D, I].
- in_proj_qkvz / in_proj_ba are fused and grouped per key head in both: rows = nk groups of
  [q(Dk) k(Dk) v(r*Dv) z(r*Dv)] resp. [b(r) a(r)], r = Hv / Hk.
- q_proj of full attention: per head [query(hd) gate(hd)] interleaved, out = H * 2 * hd.
- recurrent state: HF [B, Hv, Dk, Dv]; mlx-lm [B, Hv, Dv, Dk] (transposed). We use the HF layout.
- mlp.gate and mlp.shared_expert_gate are 8-bit (group 64); everything else quantized is 4-bit; A_log,
  dt_bias, conv1d and norms are unquantized.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from pockettitan.st_reader import st_open as safe_open  # plain reads: no Windows commit charge

from pockettitan.torch_model import dequant

BF = torch.bfloat16  # activation dtype (the test switches it to fp32 for exact equivalence)


def qmm(x, W):
    """BF x @ W.T with W fp32 (dequantized), fp32 accumulation, BF out."""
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


class Qwen3NextMoE:
    def __init__(self, path, device="cpu"):
        self.path, self.dev = Path(path), device
        self.cfg = c = json.load(open(self.path / "config.json"))
        self.q = c["quantization"]
        self.L, self.E, self.k = c["num_hidden_layers"], c["num_experts"], c["num_experts_per_tok"]
        self.norm_topk = c.get("norm_topk_prob", True)
        self.D, self.eps = c["hidden_size"], c["rms_norm_eps"]
        self.interval = c.get("full_attention_interval", 4)
        # full attention
        self.H, self.KV = c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or self.D // self.H
        self.rd = int(self.hd * c.get("partial_rotary_factor", 0.25))  # rotary dims (first rd of each head)
        # linear attention (Gated DeltaNet)
        self.Hk, self.Hv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.Dk, self.Dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.Kc = c["linear_conv_kernel_dim"]
        self.key_dim, self.value_dim = self.Hk * self.Dk, self.Hv * self.Dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        assert all(i not in c.get("mlp_only_layers", []) for i in range(self.L)) and c.get("decoder_sparse_step", 1) == 1

        self.files, res = {}, {}
        for fn in sorted(self.path.glob("*.safetensors")):
            f = safe_open(str(fn), framework="pt", device="cpu")
            for k in f.keys():
                self.files[k] = f
                if ".switch_mlp." not in k:
                    res[k] = f.get_tensor(k)
        ql = lambda n: QLinear(res, n, *self.qparams(n), device)
        dv = lambda n: res[n].to(device)
        self.embed = ql("model.embed_tokens")
        self.head = ql("model.embed_tokens") if c.get("tie_word_embeddings") else ql("lm_head")
        self.norm = dv("model.norm.weight")
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            P = dict(full=self.is_full(i), ln1=dv(p + "input_layernorm.weight"), ln2=dv(p + "post_attention_layernorm.weight"),
                     gate=ql(p + "mlp.gate"), sgate=ql(p + "mlp.shared_expert_gate"),
                     sg=ql(p + "mlp.shared_expert.gate_proj"), su=ql(p + "mlp.shared_expert.up_proj"),
                     sd=ql(p + "mlp.shared_expert.down_proj"))
            if P["full"]:
                a = p + "self_attn."
                P.update(q=ql(a + "q_proj"), k=ql(a + "k_proj"), v=ql(a + "v_proj"), o=ql(a + "o_proj"),
                         qn=dv(a + "q_norm.weight"), kn=dv(a + "k_norm.weight"))
            else:
                a = p + "linear_attn."
                cw = res[a + "conv1d.weight"]  # MLX [C, K, 1]; also accept HF [C, 1, K]
                cw = cw[..., 0] if cw.shape[-1] == 1 else cw[:, 0, :]
                P.update(qkvz=ql(a + "in_proj_qkvz"), ba=ql(a + "in_proj_ba"), out=ql(a + "out_proj"),
                         conv=cw.float().to(device), A=-res[a + "A_log"].float().exp().to(device),
                         dt=res[a + "dt_bias"].float().to(device), gn=dv(a + "norm.weight"))
            self.layers.append(P)
        self.inv_freq = (c["rope_theta"] ** (-torch.arange(0, self.rd, 2, dtype=torch.float32) / self.rd)).to(device)

    def is_full(self, i):
        return (i + 1) % self.interval == 0

    def qparams(self, name):
        o = self.q.get(name, {})
        return o.get("group_size", self.q["group_size"]), o.get("bits", self.q["bits"])

    # ---------------- state ----------------
    def new_state(self, B=1):
        """Per-layer decode state. Linear layers: conv [B, K-1, conv_dim] (BF, raw conv inputs) and rec
        [B, Hv, Dk, Dv] fp32; full layers: KV cache (None until the first token). 'pos' = tokens seen."""
        st = []
        for i in range(self.L):
            if self.is_full(i):
                st.append(dict(k=None, v=None))
            else:
                st.append(dict(conv=torch.zeros(B, self.Kc - 1, self.conv_dim, dtype=BF, device=self.dev),
                               rec=torch.zeros(B, self.Hv, self.Dk, self.Dv, dtype=torch.float32, device=self.dev)))
        return dict(layers=st, pos=0)

    # ---------------- experts ----------------
    def expert(self, i, e):
        """Dequantized fp32 weights of routed expert e of layer i, read from the safetensors mmap (only that
        expert's rows of the stacked [E, ...] tensors)."""
        W = {}
        for p in ("gate_proj", "up_proj", "down_proj"):
            n = f"model.layers.{i}.mlp.switch_mlp.{p}"
            gs, bits = self.qparams(n)
            w, s, b = (self.files[f"{n}.{x}"].get_slice(f"{n}.{x}")[e] for x in ("weight", "scales", "biases"))
            W[p] = dequant(w.view(torch.int32).to(self.dev), s.to(self.dev), b.to(self.dev), bits, gs)
        return W

    def route(self, i, x):
        """x [N, D] -> expert ids [N, k], weights fp32 [N, k]: softmax(fp32) -> top-k -> renormalize."""
        g = torch.softmax(self.layers[i]["gate"](x).float(), dim=-1)
        sc, inds = torch.topk(g, self.k, dim=-1)
        if self.norm_topk:
            sc = sc / sc.sum(-1, keepdim=True)
        return inds, sc

    def moe(self, i, x):
        """x [N, D] -> routed experts + sigmoid-gated shared expert, [N, D] BF."""
        P = self.layers[i]
        inds, sc = self.route(i, x)
        y = torch.zeros(x.shape[0], self.D, dtype=torch.float32, device=self.dev)
        for e in torch.unique(inds).tolist():
            rows, slot = torch.nonzero(inds == e, as_tuple=True)
            W = self.expert(i, e)
            xe = x[rows]
            o = qmm(F.silu(qmm(xe, W["gate_proj"])) * qmm(xe, W["up_proj"]), W["down_proj"])
            y.index_add_(0, rows, o.float() * sc[rows, slot].unsqueeze(-1))
        sh = P["sd"](F.silu(P["sg"](x)) * P["su"](x))
        y = y + torch.sigmoid(P["sgate"](x).float()) * sh.float()
        return y.to(BF)

    # ---------------- full (gated) attention ----------------
    def rope(self, x, pos):
        """Partial rotary: first rd dims of each head, half-split (non-interleaved) like HF/MLX."""
        a = pos.float()[:, None] * self.inv_freq[None]
        cos, sin = a.cos(), a.sin()
        xf = x.float()
        h = self.rd // 2
        x1, x2, rest = xf[..., :h], xf[..., h:self.rd], xf[..., self.rd:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).to(BF)

    def attn(self, i, x, pos, S):
        P = self.layers[i]
        B, T, _ = x.shape
        qg = P["q"](x).view(B, T, self.H, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:].reshape(B, T, -1)
        q = rms_norm(q, P["qn"], self.eps).transpose(1, 2)
        k = rms_norm(P["k"](x).view(B, T, self.KV, self.hd), P["kn"], self.eps).transpose(1, 2)
        v = P["v"](x).view(B, T, self.KV, self.hd).transpose(1, 2)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if S is not None and S["k"] is not None:
            k, v = torch.cat([S["k"], k], 2), torch.cat([S["v"], v], 2)
        if S is not None:
            S["k"], S["v"] = k, v
        Sl = k.shape[2]
        if T == 1:
            o = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        elif Sl == T:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            m = torch.ones(T, Sl, dtype=torch.bool, device=self.dev).tril(Sl - T)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True)
        o = o.transpose(1, 2).reshape(B, T, -1)
        o = (o.float() * torch.sigmoid(gate.float())).to(BF)
        return P["o"](o)

    # ---------------- Gated DeltaNet ----------------
    def split_qkvz(self, qkvz, ba):
        """Undo the per-key-head grouping of the fused projections."""
        B, T, _ = qkvz.shape
        r = self.Hv // self.Hk
        g = qkvz.view(B, T, self.Hk, -1)
        q, k, v, z = torch.split(g, [self.Dk, self.Dk, r * self.Dv, r * self.Dv], -1)
        b, a = torch.split(ba.view(B, T, self.Hk, 2 * r), [r, r], -1)
        return (q.reshape(B, T, -1), k.reshape(B, T, -1), v.reshape(B, T, -1), z.reshape(B, T, self.Hv, self.Dv),
                b.reshape(B, T, self.Hv), a.reshape(B, T, self.Hv))

    def linear_attn(self, i, x, S):
        """x [B, T, D]; S: dict(conv, rec) updated in place (None = zero initial state, discarded)."""
        P = self.layers[i]
        B, T, _ = x.shape
        q, k, v, z, b, a = self.split_qkvz(P["qkvz"](x), P["ba"](x))
        mixed = torch.cat([q, k, v], -1)                                     # [B, T, C] BF
        prev = S["conv"] if S is not None else torch.zeros(B, self.Kc - 1, self.conv_dim, dtype=mixed.dtype, device=self.dev)
        xin = torch.cat([prev.to(mixed.dtype), mixed], 1)                   # [B, K-1+T, C]
        if S is not None:
            S["conv"] = xin[:, -(self.Kc - 1):].clone()
        # depthwise causal conv: out[t, c] = sum_j w[c, j] * xin[t + j, c]
        xf = xin.float()
        co = sum(xf[:, j:j + T] * P["conv"][:, j] for j in range(self.Kc))
        co = F.silu(co).to(BF).float()                                     # HF casts the conv output to the model dtype
        q, k, v = torch.split(co, [self.key_dim, self.key_dim, self.value_dim], -1)
        q, k = q.view(B, T, self.Hk, self.Dk), k.view(B, T, self.Hk, self.Dk)
        v = v.view(B, T, self.Hv, self.Dv)
        r = self.Hv // self.Hk
        if r > 1:
            q, k = q.repeat_interleave(r, 2), k.repeat_interleave(r, 2)   # key head h serves value heads h*r..h*r+r-1
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * self.Dk ** -0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b.float())
        g = (P["A"] * F.softplus(a.float() + P["dt"])).exp()               # decay in (0, 1), [B, T, Hv]
        st = S["rec"] if S is not None else torch.zeros(B, self.Hv, self.Dk, self.Dv, device=self.dev)
        out = torch.empty(B, T, self.Hv, self.Dv, device=self.dev)
        for t in range(T):
            st = st * g[:, t, :, None, None]
            kt = k[:, t]                                                      # [B, Hv, Dk]
            delta = (v[:, t] - torch.einsum("bhkv,bhk->bhv", st, kt)) * beta[:, t, :, None]
            st = st + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            out[:, t] = torch.einsum("bhkv,bhk->bhv", st, q[:, t])
        if S is not None:
            S["rec"] = st
        # gated RMSNorm over Dv: w * norm(o) * silu(z)
        o = out.to(BF).float()
        o = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)).to(BF) * P["gn"].to(BF)
        o = (o.float() * F.silu(z.float())).to(BF)
        return P["out"](o.reshape(B, T, -1))

    # ---------------- forward ----------------
    @torch.no_grad()
    def forward(self, ids, state=None, log=None):
        """ids [B, T] -> final normed hidden states [B, T, D]. state=None: static forward over the whole
        sequence; otherwise state from new_state(), extended in place (decode or chunked prefill)."""
        B, T = ids.shape
        x = self.embed.rows(ids.to(self.dev))
        p0 = state["pos"] if state is not None else 0
        pos = torch.arange(p0, p0 + T, device=self.dev)
        for i in range(self.L):
            P = self.layers[i]
            S = state["layers"][i] if state is not None else None
            hn = rms_norm(x, P["ln1"], self.eps)
            a = self.attn(i, hn, pos, S) if P["full"] else self.linear_attn(i, hn, S)
            h = x + a
            m = self.moe(i, rms_norm(h, P["ln2"], self.eps).reshape(B * T, -1))
            x = h + m.view(B, T, -1)
            if log:
                log(i)
        if state is not None:
            state["pos"] = p0 + T
        return rms_norm(x, self.norm, self.eps)

    def hidden(self, ids, log=None):
        return self.forward(ids, None, log)

    def step(self, tok, state):
        """tok [B] (one token per sequence) -> normed hidden [B, D]; state updated in place."""
        return self.forward(tok.view(-1, 1), state)[:, 0]

    def logits(self, h, block=16384):
        H, out = self.head, []
        for r in range(0, H.w.shape[0], block):
            W = dequant(H.w[r:r + block], H.s[r:r + block], H.b[r:r + block], H.bits, H.gs)
            out.append(qmm(h, W))
        return torch.cat(out, -1).float()
