"""Batch-1 decoding of Qwen3-Next (80B-A3B) with the three-tier expert store of pockettitan/fast.py.

Only the model-specific parts differ from FastMoE (tiers, file reads, cache policy, CPU experts, expert kernel
and graphs are shared):
- resident weights: 12 full gated-attention layers (q_proj also emits a per-head output gate, partial RoPE on
  the first 64 of 256 dims) and 36 Gated DeltaNet layers (conv state + fp32 recurrent state per layer);
- every layer also has an always-on shared expert scaled by sigmoid(shared_expert_gate(x)); its output is
  computed in G1 and added in G2 together with the routed experts (FastMoE.extra_d);
- router: softmax in fp32, top-10 of 512, renormalized (no bf16 rounding, as pockettitan/torch_next.py).
Numerics follow pockettitan/torch_next.py (the reference, tests/test_next_equivalence.py).
The decode state (KV of the full layers, conv and recurrent states) is mutated by G1, so graph warm-up runs
are undone (see _graph).
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from pockettitan import fused as fz
from pockettitan.fast import FastMoE
from pockettitan.torch_model import BF


@triton.jit
def _delta_step(ST, Q, K, V, G, BETA, OUT, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr):
    """One Gated DeltaNet decode step for one value head and BV value columns, state read and written once:
    S = g S;  d = beta (v - S^T k);  S += k d^T;  o = S^T q   (columns of S are independent)."""
    h = tl.program_id(0)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)
    kk = tl.arange(0, DK)
    ptr = ST + h * DK * DV + kk[:, None] * DV + vv[None, :]
    st = tl.load(ptr) * tl.load(G + h)
    kvec = tl.load(K + h * DK + kk)
    qvec = tl.load(Q + h * DK + kk)
    d = (tl.load(V + h * DV + vv) - tl.sum(st * kvec[:, None], 0)) * tl.load(BETA + h)
    st = st + kvec[:, None] * d[None, :]
    tl.store(ptr, st)
    tl.store(OUT + h * DV + vv, tl.sum(st * qvec[:, None], 0))


class FastNext(FastMoE):
    def _load_resident(self, get, mat):
        c, dev = self.cfg, self.dev
        self.interval = c.get("full_attention_interval", 4)
        self.rd = int(self.hd * c.get("partial_rotary_factor", 0.25))
        self.Hk, self.Hv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.Dk, self.Dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.Kc = c["linear_conv_kernel_dim"]
        self.key_dim, self.value_dim = self.Hk * self.Dk, self.Hv * self.Dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.embed, self.head = self._embed_table(mat), mat("lm_head")
        self.norm = get("model.norm.weight").to(dev)
        self.layers, nf, nl = [], 0, 0
        for i in range(self.L):
            p = f"model.layers.{i}."
            full = (i + 1) % self.interval == 0
            P = dict(full=full, ln1=get(p + "input_layernorm.weight").to(dev),
                     ln2=get(p + "post_attention_layernorm.weight").to(dev), gate=mat(p + "mlp.gate"),
                     sgate=mat(p + "mlp.shared_expert_gate"), sg=mat(p + "mlp.shared_expert.gate_proj"),
                     su=mat(p + "mlp.shared_expert.up_proj"), sd=mat(p + "mlp.shared_expert.down_proj"))
            if full:
                a = p + "self_attn."
                P.update(j=nf, q=mat(a + "q_proj"), k=mat(a + "k_proj"), v=mat(a + "v_proj"), o=mat(a + "o_proj"),
                         qn=get(a + "q_norm.weight").to(dev), kn=get(a + "k_norm.weight").to(dev))
                nf += 1
            else:
                a = p + "linear_attn."
                cw = get(a + "conv1d.weight")
                cw = cw[..., 0] if cw.shape[-1] == 1 else cw[:, 0, :]
                P.update(j=nl, qkvz=mat(a + "in_proj_qkvz"), ba=mat(a + "in_proj_ba"), out=mat(a + "out_proj"),
                         conv=cw.float().to(dev), A=-get(a + "A_log").float().exp().to(dev),
                         dt=get(a + "dt_bias").float().to(dev), gn=get(a + "norm.weight").to(dev))
                nl += 1
            self.layers.append(P)
        self.nfull, self.nlin = nf, nl
        self.inv_freq = (c["rope_theta"] ** (-torch.arange(0, self.rd, 2, dtype=torch.float32) / self.rd)).to(dev)

    def _alloc_state(self, max_ctx):
        dev = self.dev
        self.kc = torch.zeros(self.nfull, self.KV, max_ctx, self.hd, dtype=BF, device=dev)
        self.vc = torch.zeros_like(self.kc)
        self.conv_s = torch.zeros(self.nlin, self.Kc - 1, self.conv_dim, dtype=BF, device=dev)
        self.rec_s = torch.zeros(self.nlin, self.Hv, self.Dk, self.Dv, dtype=torch.float32, device=dev)
        self.cos_d = torch.zeros(1, self.rd // 2, dtype=torch.float32, device=dev)
        self.sin_d = torch.zeros_like(self.cos_d)

    def reset(self):
        super().reset()
        self.conv_s.zero_()
        self.rec_s.zero_()

    # checkpoints: the recurrent layers cannot be rewound, so Session keeps copies of their state at the end of recent
    # prompts; a later prompt that starts with the same tokens (an agent's next turn) restarts from there
    def _state(self):
        return [self.conv_s, self.rec_s]

    def snapshot(self):
        """The state at self.pos, copied to RAM (80B: about 80 MB)."""
        return dict(pos=self.pos, t=[x.to("cpu", copy=True) for x in self._state()])

    def restore(self, snap):
        for x, v in zip(self._state(), snap["t"]):
            x.copy_(v)
        self.pos = snap["pos"]
        self.route_log.clear()

    def _prefix(self, n):
        return dict(super()._prefix(n), snap=self.snapshot())

    def _load_prefix(self, d):
        super()._load_prefix(d)
        self.restore(d["snap"])

    def prefix_bytes(self, n):
        return super().prefix_bytes(n) + sum(x.numel() * x.element_size() for x in self._state())

    # ------------------------------------------------------------------ token mixers (one token)
    def _prope(self, x):
        xf = x.float()
        h = self.rd // 2
        x1, x2, rest = xf[..., :h], xf[..., h:self.rd], xf[..., self.rd:]
        return torch.cat([x1 * self.cos_d - x2 * self.sin_d, x2 * self.cos_d + x1 * self.sin_d, rest], -1).to(BF)

    def _full_attn(self, P, h, S):
        qg = P["q"].mv(h).view(self.H, 2 * self.hd)
        q, gate = qg[:, :self.hd], qg[:, self.hd:].reshape(-1)
        q = self._prope(fz.norm(q, P["qn"], self.eps))
        k = self._prope(fz.norm(P["k"].mv(h).view(self.KV, self.hd), P["kn"], self.eps))
        v = P["v"].mv(h).view(self.KV, self.hd)
        j = P["j"]
        self.kc[j].index_copy_(1, self.pos_d, k[:, None])
        self.vc[j].index_copy_(1, self.pos_d, v[:, None])
        o = fz.attend(q, self.kc[j, :, :S], self.vc[j, :, :S], self.pos_d, self.ar[:S], self.hd ** -0.5)
        o = (o.float() * torch.sigmoid(gate.float())).to(BF)
        return P["o"].mv(o)

    def _lin_attn(self, P, h):
        r = self.Hv // self.Hk
        g = P["qkvz"].mv(h).view(self.Hk, -1)
        q, k, v, z = torch.split(g, [self.Dk, self.Dk, r * self.Dv, r * self.Dv], -1)
        b, a = torch.split(P["ba"].mv(h).view(self.Hk, 2 * r), [r, r], -1)
        z, b, a = z.reshape(self.Hv, self.Dv), b.reshape(self.Hv), a.reshape(self.Hv)
        mixed = torch.cat([q.reshape(-1), k.reshape(-1), v.reshape(-1)])
        j = P["j"]
        xin = torch.cat([self.conv_s[j], mixed[None]], 0)                  # [K, C]
        self.conv_s[j].copy_(xin[1:])
        xf = xin.float()
        co = sum(xf[t] * P["conv"][:, t] for t in range(self.Kc))
        co = F.silu(co).to(BF).float()
        q, k, v = torch.split(co, [self.key_dim, self.key_dim, self.value_dim])
        q = q.view(self.Hk, self.Dk).repeat_interleave(r, 0)
        k = k.view(self.Hk, self.Dk).repeat_interleave(r, 0)
        v = v.view(self.Hv, self.Dv)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * self.Dk ** -0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b.float())
        gd = (P["A"] * F.softplus(a.float() + P["dt"])).exp()
        out = torch.empty(self.Hv, self.Dv, dtype=torch.float32, device=self.dev)
        _delta_step[(self.Hv, self.Dv // 32)](self.rec_s[j], q.contiguous(), k.contiguous(), v.contiguous(),
                                              gd.contiguous(), beta.contiguous(), out, DK=self.Dk, DV=self.Dv, BV=32)
        o = out.to(BF).float()
        o = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)).to(BF) * P["gn"].to(BF)
        o = (o.float() * F.silu(z.float())).to(BF)
        return P["out"].mv(o.reshape(-1))

    @staticmethod
    def _topk(logits, k, allowed=None):
        g = torch.softmax(logits.float(), -1)
        if allowed is not None:
            g = g.masked_fill(~allowed, 0)
        sc, inds = torch.topk(g, k)
        return inds, sc / sc.sum()

    def _g1(self, i, S):
        P = self.layers[i]
        last = i + 1 == self.L
        nxt = self.layers[i + 1] if not last else P

        def run():
            if i == 0:
                self.x_d.copy_(self._emb())
                c, s_ = fz.rope_angles(self.pos_d, self.inv_freq)
                self.cos_d.copy_(c)
                self.sin_d.copy_(s_)
            h = fz.norm(self.x_d, P["ln1"], self.eps)
            a = self._full_attn(P, h, S) if P["full"] else self._lin_attn(P, h)
            x, h2, hg = fz.post_attn(self.x_d, a, P["ln2"], nxt["ln2"], self.eps)
            self.x_d.copy_(x)
            self.h_d.copy_(h2)
            sh = P["sd"].mv((F.silu(P["sg"].mv(h2)) * P["su"].mv(h2)))
            self.extra_d.copy_(torch.sigmoid(P["sgate"].mv(h2).float()) * sh.float())
            lg = P["gate"].mv(h2)
            inds, sc = self._topk(lg, self.k, self.allowed[i] if self.restrict else None)
            self.inds_d.copy_(inds)
            self.sc_d.copy_(sc)
            if self.sub_ranks:
                self._spares(lg)
            if self.cpu:
                self.h_h.copy_(h2, non_blocking=True)
                self.sc_h.copy_(sc, non_blocking=True)
            if not last:
                guess, gsc = self._topk(nxt["gate"].mv(hg), self.k)
                gs, ws = [inds, guess], [gsc]
                for dd in range(2, self.look + 1):  # deeper guesses: router of layer i+dd on the current residual
                    if i + dd < self.L:
                        Pd = self.layers[i + dd]
                        gd_, wd_ = self._topk(Pd["gate"].mv(fz.norm(x, Pd["ln2"], self.eps)), self.k)
                    else:
                        gd_, wd_ = guess, torch.zeros_like(gsc)  # past the last layer: weight 0, never fetched
                    gs.append(gd_)
                    ws.append(wd_)
                self.route_h[i].copy_(torch.cat(gs), non_blocking=True)
                self.gsc_h[i].copy_(torch.cat(ws), non_blocking=True)
            else:
                self.route_h[i, :self.k].copy_(inds, non_blocking=True)
        return run

    def _snap_states(self, layers):
        out = []
        for l in layers:
            P = self.layers[l]
            if not P["full"]:
                j = P["j"]
                out += [(self.conv_s[j], self.conv_s[j].clone()), (self.rec_s[j], self.rec_s[j].clone())]
        return out

    def _graph(self, key, fn):
        """Capturing runs fn once (warm-up); undo its effect on the recurrent and conv states too."""
        if self.use_graphs and key not in self.graphs:
            sv = (self.conv_s.clone(), self.rec_s.clone())
            r = super()._graph(key, fn)
            self.conv_s.copy_(sv[0])
            self.rec_s.copy_(sv[1])
            del sv
            torch.cuda.empty_cache()  # else the clone's block stays reserved after the last capture (74 MiB on the 80B)
            return r
        return super()._graph(key, fn)

    prefill_tau = None  # approximate, E59: skip rule while reading the prompt (the last token of a call stays exact); needs cpu_experts

    # E74: layer-major prompt reading. The prompt goes through the model one layer at a time, all its tokens together,
    # so each routed expert is read once per call instead of once per token that uses it (the 80B reads its whole
    # expert file, ~41 GB, about once per call; token by token it read it ~20 times for 3,000 tokens). Exact: same
    # operations as the decode path, batched (bf16 rounding points kept); the recurrent layers still advance token by
    # token inside the layer (same kernel). The last token of a call goes through the decode path (logits and buffers).
    prefill_chunk = 4096  # E74: layer-major exact prompt reading, one pass over the expert file per 4096 tokens (0 = token by token)
    prefill_min = 192     # shorter calls go token by token: one pass over the expert file costs more than they need
    batch_prefill = True  # this class implements _chunk (FastQwen4 does not)

    def _mm(self, M, x, blk=1024):
        """[T, in] -> [T, out] bf16, fp32 products (as M.mv); the weight is dequantized once for the call."""
        W = M.weight()
        out = torch.empty(x.shape[0], M.out, dtype=BF, device=self.dev)
        for r in range(0, x.shape[0], blk):
            out[r:r + blk] = (x[r:r + blk].float() @ W.T).to(BF)
        del W
        return out

    def _prope_T(self, x, cos, sin):  # x [T, heads, hd]; cos/sin [T, rd/2]
        xf, h = x.float(), self.rd // 2
        c, s_ = cos[:, None], sin[:, None]
        x1, x2, rest = xf[..., :h], xf[..., h:self.rd], xf[..., self.rd:]
        return torch.cat([x1 * c - x2 * s_, x2 * c + x1 * s_, rest], -1).to(BF)

    def _full_attn_T(self, P, h, p0, cos, sin):
        T = h.shape[0]
        qg = self._mm(P["q"], h).view(T, self.H, 2 * self.hd)
        q, gate = qg[..., :self.hd], qg[..., self.hd:].reshape(T, -1)
        q = self._prope_T(fz._rms(q, P["qn"], self.eps), cos, sin)
        k = self._prope_T(fz._rms(self._mm(P["k"], h).view(T, self.KV, self.hd), P["kn"], self.eps), cos, sin)
        v = self._mm(P["v"], h).view(T, self.KV, self.hd)
        j, S = P["j"], p0 + T
        self.kc[j, :, p0:S] = k.transpose(0, 1)
        self.vc[j, :, p0:S] = v.transpose(0, 1)
        K, V = self.kc[j, :, :S].float(), self.vc[j, :, :S].float()
        ar = torch.arange(S, device=self.dev)
        o = torch.empty(T, self.H * self.hd, dtype=BF, device=self.dev)
        qb = max(1, (64 << 20) // (self.H * S * 4))  # query block: ~64 MB of scores whatever the context
        for r in range(0, T, qb):  # query blocks: the score matrix stays small
            qq = q[r:r + qb].float().view(-1, self.KV, self.H // self.KV, self.hd)
            att = torch.einsum("tkgd,ksd->tkgs", qq, K) * self.hd ** -0.5
            last = torch.arange(p0 + r, p0 + r + qq.shape[0], device=self.dev)
            att.masked_fill_(ar[None, None, None, :] > last[:, None, None, None], float("-inf"))
            att = torch.softmax(att, -1)
            o[r:r + qb] = torch.einsum("tkgs,ksd->tkgd", att, V).to(BF).reshape(qq.shape[0], -1)
        o = (o.float() * torch.sigmoid(gate.float())).to(BF)
        return self._mm(P["o"], o)

    def _lin_attn_T(self, P, h):
        T, r = h.shape[0], self.Hv // self.Hk
        g = self._mm(P["qkvz"], h).view(T, self.Hk, -1)
        q, k, v, z = torch.split(g, [self.Dk, self.Dk, r * self.Dv, r * self.Dv], -1)
        b, a = torch.split(self._mm(P["ba"], h).view(T, self.Hk, 2 * r), [r, r], -1)
        z, b, a = z.reshape(T, self.Hv, self.Dv), b.reshape(T, self.Hv), a.reshape(T, self.Hv)
        mixed = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], -1)
        j = P["j"]
        xin = torch.cat([self.conv_s[j], mixed], 0)                        # [K-1+T, C]
        self.conv_s[j].copy_(xin[T:])
        xf = xin.float()
        co = xf[0:T] * P["conv"][:, 0]  # same fp32 order as sum(...), one buffer
        for t in range(1, self.Kc):
            co.addcmul_(xf[t:t + T], P["conv"][:, t])
        co = F.silu(co).to(BF).float()
        q, k, v = torch.split(co, [self.key_dim, self.key_dim, self.value_dim], -1)
        q = q.reshape(T, self.Hk, self.Dk).repeat_interleave(r, 1)
        k = k.reshape(T, self.Hk, self.Dk).repeat_interleave(r, 1)
        v = v.reshape(T, self.Hv, self.Dv).contiguous()
        q = (q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * self.Dk ** -0.5).contiguous()
        k = (k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)).contiguous()
        beta = torch.sigmoid(b.float()).contiguous()
        gd = (P["A"] * F.softplus(a.float() + P["dt"])).exp().contiguous()
        out = torch.empty(T, self.Hv, self.Dv, dtype=torch.float32, device=self.dev)
        st, grid = self.rec_s[j], (self.Hv, self.Dv // 32)
        for t in range(T):  # the recurrence, token by token, with the decode kernel
            _delta_step[grid](st, q[t], k[t], v[t], gd[t], beta[t], out[t], DK=self.Dk, DV=self.Dv, BV=32)
        o = out.to(BF).float()
        o = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)).to(BF) * P["gn"].to(BF)
        o = (o.float() * F.silu(z.float())).to(BF)
        return self._mm(P["out"], o.reshape(T, -1))

    def _expert_blobs(self, i, uniq, nbuf=8):
        """Yield (expert, GPU blob) for the experts of layer i: cached ones from their tier, the others read from
        disk in file order through a ring of pinned buffers (nbuf reads in flight, nothing evicted)."""
        from collections import deque
        cached = [e for e in uniq if (i, e) in self.loc or (i, e) in self.inflight]
        for e in cached:
            yield e, self._blob((i, e))
        miss = [e for e in uniq if (i, e) not in self.loc and (i, e) not in self.inflight]
        if not miss:
            return
        if getattr(self, "_pf_bufs", None) is None:
            self._pf_bufs = [torch.empty(self.EB, dtype=torch.uint8, pin_memory=True) for _ in range(nbuf)]
        bufs, q = self._pf_bufs, deque()
        todo = iter(miss)
        for b in bufs:
            e = next(todo, None)
            if e is None:
                break
            q.append((e, b, self._read_blob(b.data_ptr(), (i, e))))
        try:
            while q:
                e, b, fut = q.popleft()
                fut.result()
                g = b.to(self.dev)  # blocking copy: the buffer is free again when it returns
                self.stats["prefill_reads"] = self.stats.get("prefill_reads", 0) + 1
                nxt = next(todo, None)
                if nxt is not None:
                    q.append((nxt, b, self._read_blob(b.data_ptr(), (i, nxt))))
                yield e, g
        finally:  # an error or a cancel mid-layer: no read may still be writing into a buffer the next call reuses
            for _, _, f in q:
                f.exception()

    @torch.no_grad()
    def _chunk(self, ids):
        """Feed len(ids) prompt tokens layer by layer (exact, see prefill_chunk); routing goes to route_log."""
        T, p0 = len(ids), self.pos
        assert p0 + T < self.max_ctx, "context full"
        assert not self.restrict, "restricted routing is decode-only"
        dev = self.dev
        x = self.embed.rows(torch.tensor(ids, device=dev))
        cos, sin = fz.rope_angles(torch.arange(p0, p0 + T, device=dev), self.inv_freq)
        R = torch.zeros(T, self.L, 3, self.k, dtype=torch.long)
        for i, P in enumerate(self.layers):
            h = fz._rms(x, P["ln1"], self.eps)
            a = self._full_attn_T(P, h, p0, cos, sin) if P["full"] else self._lin_attn_T(P, h)
            x = x + a
            h2 = fz._rms(x, P["ln2"], self.eps)
            sh = self._mm(P["sd"], F.silu(self._mm(P["sg"], h2)) * self._mm(P["su"], h2))
            y = torch.sigmoid(self._mm(P["sgate"], h2).float()) * sh.float()
            g = torch.softmax(self._mm(P["gate"], h2).float(), -1)
            sc, inds = torch.topk(g, self.k, dim=-1)
            sc = sc / sc.sum(-1, keepdim=True)
            w = sc.to(BF)
            inA = torch.zeros(self.E, dtype=torch.bool)
            for e, blob in self._expert_blobs(i, torch.unique(inds).tolist()):
                inA[e] = self.loc.get((i, e), (None,))[0] == "A"
                rows, slot = torch.nonzero(inds == e, as_tuple=True)
                W = self._expert_weights(blob)
                gu = (h2[rows].float() @ W[0].T).to(BF)
                act = F.silu(gu[:, :self.I]) * gu[:, self.I:]
                out = (act.float() @ W[1].T).to(BF)
                y.index_add_(0, rows, (out * w[rows, slot, None]).float())
            x = x + y.to(BF)
            ic = inds.cpu()
            R[:, i, 0] = ic
            R[:, i, 1] = inA[ic].long()
        self.pos += T
        self.route_log.extend(R.unbind(0))
        self.update_cache()  # the cache scores see every prompt token, as token by token

    @torch.no_grad()
    def prefill(self, ids):
        """Prompt fed token by token through the decode path (the recurrent layers need it in order). Unless prefill_tau is set,
        exact but for plane_theta, if set (3-bit loads): the skip rule and deferral are off, as in bench/fast_quality_decode.py, so the published quality
        covers the timed path. The cache scores are updated per token (otherwise all ties -> bad evictions).
        With prefill_chunk (exact only), calls of prefill_min tokens or more go layer by layer instead (_chunk)."""
        ids = list(ids)
        if (self.prefill_chunk and self.batch_prefill and self.prefill_tau is None and self.theta is None and self.tau is None
                and len(ids) > self.prefill_min):
            self.phase = "prefill"
            try:
                body = ids[:-1]
                for c in range(0, len(body), self.prefill_chunk):
                    self._chunk(body[c:c + self.prefill_chunk])
            finally:
                self.phase = "decode"
            ids = ids[-1:]
        self.phase = "prefill"
        h, saved = None, (self.skip_tau, self.defer_cap)
        self.defer_cap = 0
        assert self.prefill_tau is None or self.cpu, "prefill_tau needs cpu_experts"
        try:
            for n, t in enumerate(ids):
                self.skip_tau = self.prefill_tau if n + 1 < len(ids) else None
                h = self.step(t)
                if n + 1 < len(ids):  # the caller accounts the last token
                    self.update_cache()
        finally:
            self.skip_tau, self.defer_cap = saved
            self.phase = "decode"
        return h


def make_engine(path, **kw):
    import json
    from pathlib import Path
    mt = json.load(open(Path(path) / "config.json"))["model_type"]
    if mt == "qwen4_moe":
        from pockettitan.fast_qwen4 import FastQwen4
        eng = FastQwen4(path, **kw)
    else:
        eng = (FastNext if mt == "qwen3_next" else FastMoE)(path, **kw)
    eng.auto_trim()  # loading done: its leftovers must not add to the first answer's peak (+ once more after warm-up)
    return eng
